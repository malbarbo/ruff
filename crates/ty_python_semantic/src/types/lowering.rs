//! Queries that tell the spython compiler the shape of each value.
//!
//! Every answer is a plain enum of the compiler's own, so the compiler never
//! names a type of ty and never compares printed names.

use ruff_db::files::File;
use ruff_python_ast as ast;
use ruff_text_size::{Ranged, TextRange};
use ty_module_resolver::file_to_module;
use ty_python_core::ast_ids::HasScopedUseId;
use ty_python_core::definition::Definition;
use ty_python_core::{place_table, semantic_index};

use crate::place::{
    implicit_builtins_symbol, module_type_implicit_global_symbol, place_from_bindings,
};
use crate::semantic_model::{HasDefinition, HasType, SemanticModel};
use crate::types::class::CodeGeneratorKind;
use crate::types::enums::enum_metadata;
use crate::types::literal::LiteralValueTypeKind;
use crate::types::set_theoretic::KnownUnion;
use crate::types::signatures::Signature;
use crate::types::{
    BoundTypeVarInstance, ClassBase, ClassLiteral, ClassType, IntersectionType, KnownClass,
    KnownInstanceType, Type, TypeVarBoundOrConstraints,
};
use crate::{Db, ProgramEnvironment};

/// A class, named by where it is defined.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClassId {
    pub file: File,
    pub range: TextRange,
    pub name: String,
    pub known: Option<KnownClass>,
}

/// A function, named by where it is defined.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DefId {
    pub file: File,
    pub range: TextRange,
    pub name: String,
}

/// A type variable other than `Self`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeVarShape {
    pub name: String,
    /// The file that defines the variable, and `None` for a variable that
    /// ty makes.
    pub file: Option<File>,
    /// The bound, the union of the constraints, or `object` for a variable
    /// with neither, after narrowing.
    pub upper_bound: Box<Shape>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    Int,
    IntLit(i64),
    /// `float`, and the `int | float` that ty reads `float` as.
    Float,
    Bool,
    BoolLit(bool),
    Str,
    StrLit(String),
    None,
    List(Box<Shape>),
    Dict(Box<Shape>, Box<Shape>),
    Set(Box<Shape>),
    Tuple(Vec<Shape>),
    TupleOf(Box<Shape>),
    Instance(ClassId, Vec<Shape>),
    Class(ClassId),
    /// `type[C]`, the class `C` or a class that descends from it, where
    /// `Class` is the class `C` alone.
    SubclassOf(ClassId),
    EnumMember(ClassId, String),
    Function(DefId),
    BoundMethod(Box<Shape>, DefId),
    /// A callable with the shapes of its parameters and of its result,
    /// where the last of the parameters, as many as the count says, have
    /// a default.
    Callable(Vec<Shape>, Box<Shape>, usize),
    /// A callable that binds the arguments of a call when it runs: one whose
    /// signature has `*args` or `**kwargs`, or the one of a method with a
    /// default or a keyword-only parameter, which an override may change. A
    /// method of a stub or of the prelude of spython is no such one. The shape
    /// of `Callable[..., int]` is [`Shape::Any`].
    RunTimeCallable,
    TypeVar(TypeVarShape),
    Union(Vec<Shape>),
    Module(String),
    /// A value that stands for a type in an annotation, as `A | B`, a
    /// `NewType`, a `TypeVar` or the alias of a `type` statement.
    TypeForm,
    Never,
    Any,
    Other(String),
}

pub struct Param {
    pub name: String,
    pub shape: Shape,
    pub has_default: bool,
}

pub struct FunctionInfo {
    pub id: DefId,
    pub params: Vec<Param>,
    pub ret: Shape,
}

pub struct Method {
    pub name: String,
    pub def: Option<DefId>,
    /// The nearest class up the MRO that also defines the method.
    pub overrides: Option<ClassId>,
}

pub struct Field {
    pub name: String,
    pub shape: Shape,
    pub has_default: bool,
}

pub struct ClassInfo {
    pub id: ClassId,
    pub mro: Vec<ClassId>,
    /// The instances of the first base, with its type arguments, as
    /// `Iter[T]` for `class ListIter[T](Iter[T])`.
    pub base: Option<Shape>,
    pub methods: Vec<Method>,
    /// Attributes bound on `self` in a method of this class, in the order of
    /// first binding.
    pub instance_attributes: Vec<Field>,
    pub dataclass_fields: Option<Vec<Field>>,
    pub enum_members: Option<Vec<(String, Shape)>>,
    pub match_args: Option<Vec<String>>,
}

pub enum CallTarget {
    Function(DefId),
    /// A method looked up on the receiver; `class` is where the lookup found it.
    Method {
        receiver: Shape,
        class: ClassId,
        def: DefId,
    },
    Constructor(ClassId),
    Other(Shape),
}

pub struct ArgBinding {
    pub parameter: Option<usize>,
    pub parameter_name: Option<String>,
    pub parameter_shape: Option<Shape>,
}

/// The shape of an instance of `object`.
pub fn object_shape(model: &SemanticModel<'_>) -> Shape {
    let (db, env) = (model.db(), model.program_environment());
    shape(db, &env, KnownClass::Object.to_instance(db, &env))
}

/// The shape of `expr` at the point where it appears, after narrowing.
pub fn expr_shape<T: HasType + ?Sized>(model: &SemanticModel<'_>, expr: &T) -> Option<Shape> {
    let ty = expr.inferred_type(model)?;
    Some(shape(model.db(), &model.program_environment(), ty))
}

/// Returns `true` if only a test, as `hasattr(x, "name")`, tells that the object
/// of `attr` has the attribute, in one of the types of a union at least, `false`
/// otherwise.
pub fn is_tested_attribute(model: &SemanticModel<'_>, attr: &ast::ExprAttribute) -> bool {
    fn is_tested<'db>(db: &'db dyn Db, ty: Type<'db>, name: &str) -> bool {
        match ty {
            Type::Union(union) => (union.elements(db).iter()).any(|ty| is_tested(db, *ty, name)),
            Type::Intersection(i) => i.iter_positive(db).any(|ty| is_tested(db, ty, name)),
            Type::ProtocolInstance(protocol) => {
                protocol.class_origin(db).is_none()
                    && protocol.interface(db).includes_member(db, name)
            }
            _ => false,
        }
    }
    (attr.value.inferred_type(model)).is_some_and(|ty| is_tested(model.db(), ty, &attr.attr))
}

/// The shape of each constraint of the type variable that is the type of both
/// `left` and `right`, and `None` when it has no constraints or when the two
/// have other types. Values of the two have the type of one constraint, so
/// an operator on them takes the pairs of each constraint alone.
pub fn shared_constraints(
    model: &SemanticModel<'_>,
    left: &ast::Expr,
    right: &ast::Expr,
) -> Option<Vec<Shape>> {
    let db = model.db();
    let env = model.program_environment();
    let (Type::TypeVar(left), Type::TypeVar(right)) =
        (left.inferred_type(model)?, right.inferred_type(model)?)
    else {
        return None;
    };
    if left.identity(db) != right.identity(db) {
        return None;
    }
    let constraints = left.typevar(db).constraints(db, &env)?;
    Some(constraints.iter().map(|ty| shape(db, &env, *ty)).collect())
}

/// The shape that the annotation of `ann` declares.
pub fn declared_shape(model: &SemanticModel<'_>, ann: &ast::StmtAnnAssign) -> Option<Shape> {
    let db = model.db();
    let index = semantic_index(db, model.program_file());
    let ty =
        index.definitions(ann).iter().find_map(|def| {
            match crate::types::inferred_declaration(db, *def) {
                crate::types::infer::InferredDeclaration::Declared(t) => t.inner_type(),
                crate::types::infer::InferredDeclaration::Rejected => None,
            }
        })?;
    Some(shape(db, &model.program_environment(), ty))
}

/// The declared shape of the place that the assignment target `target`
/// binds: the annotation of the variable, or the declared type of the
/// attribute. `None` when nothing declares the place.
pub fn slot_shape(model: &SemanticModel<'_>, target: &ast::Expr) -> Option<Shape> {
    let db = model.db();
    let env = model.program_environment();
    match target {
        ast::Expr::Name(name) => {
            let index = semantic_index(db, model.program_file());
            declared_at(model, *index.definitions(name).first()?)
        }
        ast::Expr::Attribute(attr) => {
            let receiver = attr.value.inferred_type(model)?;
            let ty = receiver
                .member(db, &env, attr.attr.as_str())
                .place
                .ignore_possibly_undefined()?;
            Some(shape(db, &env, ty))
        }
        _ => None,
    }
}

/// The declared shape of the name that `named` assigns, as [`slot_shape`]
/// gives it for the target of an assignment. The definition of a `:=` is
/// the node of the `:=`, not of its target.
pub fn named_shape(model: &SemanticModel<'_>, named: &ast::ExprNamed) -> Option<Shape> {
    let index = semantic_index(model.db(), model.program_file());
    declared_at(model, *index.definitions(named).first()?)
}

/// The shape that the declarations of the place of `def` give at `def`.
fn declared_at(model: &SemanticModel<'_>, def: Definition<'_>) -> Option<Shape> {
    let db = model.db();
    let env = model.program_environment();
    let use_def = ty_python_core::use_def_map(db, def.scope(db));
    let declared =
        crate::place::place_from_declarations(db, &env, use_def.declarations_at_binding(def))
            .ignore_conflicting_declarations();
    let ty = declared.place.ignore_possibly_undefined()?;
    Some(shape(db, &env, ty))
}

/// Returns `true` if the scope of `name` binds the name on every path that
/// reaches the read, `false` otherwise. The bindings of other scopes, such as
/// the builtins, do not count.
pub fn is_definitely_bound(model: &SemanticModel<'_>, name: &ast::ExprName) -> bool {
    let db = model.db();
    let file = model.program_file();
    let Some(scope) = model.scope(name.into()) else {
        return false;
    };
    let use_def = semantic_index(db, file).use_def_map(scope);
    place_from_bindings(
        db,
        &model.program_environment(),
        use_def.bindings_at_use(name.scoped_use_id(db, file)),
    )
    .place
    .is_definitely_bound()
}

/// Returns `true` if a read in the module that finds no binding of `name` in
/// the module finds one among the builtins or the globals that every module
/// has, such as `__name__`, `false` otherwise.
pub fn is_implicit_global(model: &SemanticModel<'_>, name: &str) -> bool {
    let db = model.db();
    !module_type_implicit_global_symbol(db, model.program_file(), name)
        .place
        .is_undefined()
        || !implicit_builtins_symbol(db, &model.program_environment(), name)
            .place
            .is_undefined()
}

pub fn function_info(
    model: &SemanticModel<'_>,
    def: &ast::StmtFunctionDef,
) -> Option<FunctionInfo> {
    let db = model.db();
    let env = model.program_environment();
    let f = match def.inferred_type(model)? {
        Type::FunctionLiteral(f) => f,
        // A `def` with `@property` or `@x.setter` gives a property, whose
        // getter or setter is the function of the `def`.
        Type::PropertyInstance(property) => {
            let definition = def.definition(model);
            [property.getter(db), property.setter(db)]
                .into_iter()
                .find_map(|accessor| match accessor {
                    Some(Type::FunctionLiteral(f)) if f.definition(db) == definition => Some(f),
                    _ => None,
                })?
        }
        _ => return None,
    };
    // The signature of the `def` itself, which is the implementation of an
    // overloaded function.
    let sig = f.last_definition_signature(db);
    let params = sig
        .parameters()
        .iter()
        .map(|p| Param {
            name: p.name().map(ToString::to_string).unwrap_or_default(),
            shape: shape(db, &env, p.annotated_type()),
            has_default: p.default_type(db).is_some(),
        })
        .collect();
    Some(FunctionInfo {
        id: def_id(db, f.definition(db), f.name(db).as_str()),
        params,
        ret: shape(db, &env, sig.return_ty),
    })
}

pub fn class_info(model: &SemanticModel<'_>, def: &ast::StmtClassDef) -> Option<ClassInfo> {
    let db = model.db();
    let env = model.program_environment();
    let Type::ClassLiteral(class) = def.inferred_type(model)? else {
        return None;
    };
    let mro: Vec<ClassLiteral> = class
        .iter_mro(db)
        .filter_map(|base| match base {
            ClassBase::Class(c) => Some(c.class_literal(db)),
            _ => None,
        })
        .collect();

    let base = class.iter_mro(db).nth(1).and_then(|base| match base {
        ClassBase::Class(c) => Some(shape(db, &env, Type::instance(db, &env, c))),
        _ => None,
    });

    let static_class = class.as_static()?;
    let body = static_class.body_scope(db);
    let mut methods = Vec::new();
    for stmt in &def.body {
        if let ast::Stmt::FunctionDef(f) = stmt {
            let name = f.name.to_string();
            let overrides = mro[1..]
                .iter()
                .find(|c| defines(db, **c, &name))
                .map(|c| class_id(db, *c));
            let id = match f.inferred_type(model) {
                Some(Type::FunctionLiteral(ft)) => Some(def_id(db, ft.definition(db), &name)),
                _ => None,
            };
            methods.push(Method {
                name,
                def: id,
                overrides,
            });
        }
    }

    // `self.x = ...` in any method: the attributes live in the scopes of the
    // methods, as members of `self`.
    let index = semantic_index(db, model.program_file());
    let mut instance_attributes = Vec::new();
    let file_scope = body.file_scope_id(db);
    for child in index.child_scopes(file_scope) {
        let (child_id, _) = child;
        for member in index
            .place_table(child_id)
            .defined_instance_attribute_names()
        {
            let name = member.to_string();
            if instance_attributes.iter().any(|f: &Field| f.name == name) {
                continue;
            }
            let ty = Type::instance(db, &env, ClassType::NonGeneric(class))
                .member(db, &env, &name)
                .place
                .ignore_possibly_undefined()
                .unwrap_or(Type::unknown());
            instance_attributes.push(Field {
                name,
                shape: shape(db, &env, ty),
                has_default: false,
            });
        }
    }

    let dataclass_fields = match CodeGeneratorKind::from_class(db, class) {
        Some(kind @ CodeGeneratorKind::DataclassLike(_)) => Some(
            static_class
                .fields(db, None, kind)
                .iter()
                .map(|(name, field)| Field {
                    name: name.to_string(),
                    shape: shape(db, &env, field.declared_ty),
                    has_default: !field.is_required(),
                })
                .collect(),
        ),
        _ => None,
    };

    let enum_members = enum_metadata(db, class).map(|meta| {
        meta.members
            .iter()
            .map(|(name, value)| (name.to_string(), shape(db, &env, *value)))
            .collect()
    });

    let match_args = Type::ClassLiteral(class)
        .member(db, &env, "__match_args__")
        .place
        .ignore_possibly_undefined()
        .and_then(|ty| match shape(db, &env, ty) {
            Shape::Tuple(items) => Some(
                items
                    .into_iter()
                    .filter_map(|s| match s {
                        Shape::StrLit(s) => Some(s),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        });

    Some(ClassInfo {
        id: class_id(db, class),
        mro: mro.iter().map(|c| class_id(db, *c)).collect(),
        base,
        methods,
        instance_attributes,
        dataclass_fields,
        enum_members,
        match_args,
    })
}

/// The type of an instance of `def`, a class of the program, with the
/// default specialization of its type variables.
fn instance_of<'db>(model: &SemanticModel<'db>, def: &ast::StmtClassDef) -> Option<Type<'db>> {
    let db = model.db();
    match def.inferred_type(model)? {
        Type::ClassLiteral(class) => Some(Type::instance(
            db,
            &model.program_environment(),
            class.default_specialization(db),
        )),
        _ => None,
    }
}

/// Returns `true` if an instance of `class` is assignable to `protocol`,
/// both classes of the program, each with the model of its file, `false`
/// otherwise.
pub fn satisfies<'db>(
    (model, class): (&SemanticModel<'db>, &ast::StmtClassDef),
    (protocol_model, protocol): (&SemanticModel<'db>, &ast::StmtClassDef),
) -> bool {
    match (
        instance_of(model, class),
        instance_of(protocol_model, protocol),
    ) {
        (Some(class), Some(protocol)) => {
            class.is_assignable_to(model.db(), &model.program_environment(), protocol)
        }
        _ => false,
    }
}

/// Returns `true` if the class object of `class`, as a value of
/// `type[class]`, is assignable to `protocol`, both classes of the
/// program, each with the model of its file, `false` otherwise.
pub fn class_object_satisfies<'db>(
    (model, class): (&SemanticModel<'db>, &ast::StmtClassDef),
    (protocol_model, protocol): (&SemanticModel<'db>, &ast::StmtClassDef),
) -> bool {
    match (
        class.inferred_type(model),
        instance_of(protocol_model, protocol),
    ) {
        (Some(object @ Type::ClassLiteral(_)), Some(protocol)) => {
            object.is_assignable_to(model.db(), &model.program_environment(), protocol)
        }
        _ => false,
    }
}

/// Returns `true` if an instance of a builtin class that a program makes
/// without a `class` statement, as `str`, `list` or a function, is
/// assignable to `protocol`, a class of the program, `false` otherwise.
pub fn builtin_satisfies(model: &SemanticModel<'_>, protocol: &ast::StmtClassDef) -> bool {
    let db = model.db();
    let env = model.program_environment();
    let Some(protocol) = instance_of(model, protocol) else {
        return false;
    };
    [
        KnownClass::Bool,
        KnownClass::Int,
        KnownClass::Float,
        KnownClass::Str,
        KnownClass::NoneType,
        KnownClass::List,
        KnownClass::Range,
        KnownClass::Set,
        KnownClass::FrozenSet,
        KnownClass::Dict,
        KnownClass::Type,
        KnownClass::FunctionType,
        KnownClass::MethodType,
        KnownClass::BuiltinFunctionType,
        KnownClass::BaseException,
    ]
    .into_iter()
    .map(|known| known.to_instance(db, &env))
    .chain([Type::homogeneous_tuple(db, &env, Type::unknown())])
    .any(|instance| instance.is_assignable_to(db, &env, protocol))
}

/// A builtin type whose values a program makes without a `class`
/// statement and without a class of its own in the lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Builtin {
    Bool,
    Int,
    Float,
    Str,
    None,
    /// A function, a bound method or a builtin function.
    Function,
}

/// The builtin types whose values are assignable to `protocol`, a class of
/// the program, in the order of [`Builtin`].
pub fn builtins_satisfying(
    model: &SemanticModel<'_>,
    protocol: &ast::StmtClassDef,
) -> Vec<Builtin> {
    let db = model.db();
    let env = model.program_environment();
    let Some(protocol) = instance_of(model, protocol) else {
        return Vec::new();
    };
    let satisfies =
        |known: KnownClass| (known.to_instance(db, &env)).is_assignable_to(db, &env, protocol);
    [
        (Builtin::Bool, &[KnownClass::Bool][..]),
        (Builtin::Int, &[KnownClass::Int]),
        (Builtin::Float, &[KnownClass::Float]),
        (Builtin::Str, &[KnownClass::Str]),
        (Builtin::None, &[KnownClass::NoneType]),
        (
            Builtin::Function,
            &[
                KnownClass::FunctionType,
                KnownClass::MethodType,
                KnownClass::BuiltinFunctionType,
            ],
        ),
    ]
    .into_iter()
    .filter(|(_, classes)| classes.iter().any(|known| satisfies(*known)))
    .map(|(builtin, _)| builtin)
    .collect()
}

pub fn call_target(model: &SemanticModel<'_>, call: &ast::ExprCall) -> Option<CallTarget> {
    let db = model.db();
    let env = model.program_environment();
    let callee = known_part(db, call.func.inferred_type(model)?);
    Some(match callee {
        Type::FunctionLiteral(f) => {
            CallTarget::Function(def_id(db, f.definition(db), f.name(db).as_str()))
        }
        Type::BoundMethod(m) => {
            let f = m.function(db)?;
            let def = f.definition(db);
            CallTarget::Method {
                receiver: shape(db, &env, m.self_instance(db)),
                class: index_class_of(db, def)?,
                def: def_id(db, def, f.name(db).as_str()),
            }
        }
        Type::ClassLiteral(c) => CallTarget::Constructor(class_id(db, c)),
        Type::GenericAlias(a) => {
            CallTarget::Constructor(class_id(db, ClassLiteral::Static(a.origin(db))))
        }
        other => CallTarget::Other(shape(db, &env, other)),
    })
}

/// For each argument of `call`, the parameter that takes it, with the
/// parameter's type after the call specializes it. `None` for a call of an
/// overloaded function with an implementation, whose arguments the checker
/// binds to the parameters of an overload and not of the implementation.
pub fn call_bindings(model: &SemanticModel<'_>, call: &ast::ExprCall) -> Option<Vec<ArgBinding>> {
    let db = model.db();
    let env = model.program_environment();
    let callee = known_part(db, call.func.inferred_type(model)?);
    let function = match callee {
        Type::FunctionLiteral(f) => Some(f),
        Type::BoundMethod(m) => m.function(db),
        _ => None,
    };
    if function.is_some_and(|f| f.literal(db).has_separate_implementation(db)) {
        return None;
    }
    let details = crate::types::ide_support::resolved_signature(model, callee, call)?;
    Some(
        details
            .argument_to_parameter_mapping
            .iter()
            .map(|m| {
                let index = m.parameters.first().map(|p| p.index);
                let param = index.and_then(|i| details.parameters.get(i));
                ArgBinding {
                    parameter: index,
                    parameter_name: param.map(|p| p.name.clone()),
                    parameter_shape: param.map(|p| shape(db, &env, p.ty)),
                }
            })
            .collect(),
    )
}

/// The class up the MRO of the receiver that defines `attr.attr`.
pub fn attribute_owner(model: &SemanticModel<'_>, attr: &ast::ExprAttribute) -> Option<ClassId> {
    let db = model.db();
    let env = model.program_environment();
    let receiver = known_part(db, attr.value.inferred_type(model)?);
    let class = match receiver {
        Type::NominalInstance(i) => i.class(db, &env).class_literal(db),
        Type::ClassLiteral(c) => c,
        Type::SubclassOf(s) => s.subclass_of().into_class(db, &env)?.class_literal(db),
        _ => return None,
    };
    let name = attr.attr.as_str();
    let index_owner = class
        .iter_mro(db)
        .filter_map(|b| match b {
            ClassBase::Class(c) => Some(c.class_literal(db)),
            _ => None,
        })
        .find(|c| defines(db, *c, name) || defines_on_self(db, *c, name))?;
    Some(class_id(db, index_owner))
}

fn defines(db: &dyn Db, class: ClassLiteral<'_>, name: &str) -> bool {
    let Some(s) = class.as_static() else {
        return false;
    };
    let table = place_table(db, s.body_scope(db));
    table
        .symbol_id(name)
        .is_some_and(|id| table.symbol(id).is_bound() || table.symbol(id).is_declared())
}

fn defines_on_self(db: &dyn Db, class: ClassLiteral<'_>, name: &str) -> bool {
    let Some(s) = class.as_static() else {
        return false;
    };
    let body = s.body_scope(db);
    let index = semantic_index(db, body.program_file(db));
    index
        .child_scopes(body.file_scope_id(db))
        .any(|(child, _)| {
            index
                .place_table(child)
                .defined_instance_attribute_names()
                .any(|m| m == name)
        })
}

fn index_class_of(db: &dyn Db, def: ty_python_core::definition::Definition<'_>) -> Option<ClassId> {
    let scope = def.scope(db);
    let index = semantic_index(db, scope.program_file(db));
    let class_node = scope.node(db).as_class()?;
    let class_def = index.expect_single_definition(class_node);
    match crate::types::binding_type(db, class_def) {
        Type::ClassLiteral(c) => Some(class_id(db, c)),
        _ => None,
    }
}

fn class_id(db: &dyn Db, class: ClassLiteral<'_>) -> ClassId {
    ClassId {
        file: class.file(db),
        range: class.header_range(db),
        name: class.name(db).to_string(),
        known: class.known(db),
    }
}

/// Returns `true` if `def` is in a module of the prelude of spython, whose
/// methods have no override in a program, `false` otherwise.
fn is_of_prelude(db: &dyn Db, def: Definition<'_>) -> bool {
    file_to_module(db, def.program_file(db).resolver_file(db))
        .is_some_and(|module| module.name(db).components().next() == Some("__spython_prelude__"))
}

/// The shape of a callable with the signature `sig`, whose types have the
/// shapes that `shape` gives.
fn signature_shape<'db>(
    db: &'db dyn Db,
    shape: &dyn Fn(Type<'db>) -> Shape,
    sig: &Signature<'db>,
) -> Shape {
    let params = sig.parameters();
    let of_method = (sig.definition()).is_some_and(|def| {
        !def.file(db).is_stub(db)
            && !is_of_prelude(db, def)
            && def.scope(db).node(db).scope_kind().is_class()
    });
    if (params.iter()).any(|p| {
        p.is_variadic()
            || p.is_keyword_variadic()
            || of_method && (p.has_default() || p.is_keyword_only())
    }) {
        return Shape::RunTimeCallable;
    }
    Shape::Callable(
        (params.iter()).map(|p| shape(p.annotated_type())).collect(),
        Box::new(shape(sig.return_ty)),
        (params.iter().rev())
            .take_while(|p| p.has_default())
            .count(),
    )
}

/// The shape of a callable with the overloads `sigs`: the one of the
/// implementation of their function, or the one that every overload has, as
/// the two of `str.lower`. `None` when there is neither.
fn overloads_shape<'db>(
    db: &'db dyn Db,
    env: &ProgramEnvironment<'db>,
    shape: &dyn Fn(Type<'db>) -> Shape,
    sigs: &[&Signature<'db>],
) -> Option<Shape> {
    let (first, rest) = sigs.split_first()?;
    if let Some(sig) = (first.definition()).and_then(|def| implementation(db, env, def)) {
        return Some(signature_shape(db, shape, sig));
    }
    let callable = signature_shape(db, shape, first);
    (rest.iter())
        .all(|sig| signature_shape(db, shape, sig) == callable)
        .then_some(callable)
}

/// The signature of the implementation of the function of a module or of a
/// function that has `overload` among its overloads. A method is left out,
/// since the signature of its value has no `self`.
fn implementation<'db>(
    db: &'db dyn Db,
    env: &ProgramEnvironment<'db>,
    overload: Definition<'db>,
) -> Option<&'db Signature<'db>> {
    let scope = overload.scope(db);
    if scope.node(db).as_class().is_some() {
        return None;
    }
    let use_def = ty_python_core::use_def_map(db, scope);
    let bindings = use_def.end_of_scope_bindings(overload.place(db));
    let place = place_from_bindings(db, env, bindings).place;
    let Type::FunctionLiteral(function) = place.ignore_possibly_undefined()? else {
        return None;
    };
    if !function.literal(db).has_separate_implementation(db) {
        return None;
    }
    (function.signature(db).iter())
        .any(|known| known.definition() == Some(overload))
        .then(|| function.last_definition_signature(db))
}

fn def_id(db: &dyn Db, def: ty_python_core::definition::Definition<'_>, name: &str) -> DefId {
    let file = def.file(db);
    let module = ruff_db::parsed::parsed_module(db, def.scope(db).python_file(db)).load(db);
    DefId {
        file,
        range: def.focus_range(db, &module).range(),
        name: name.to_string(),
    }
}

/// The part of `ty` that is not dynamic, when `ty` is an intersection with one
/// such positive part, and `ty` itself otherwise. The test
/// `isinstance(a, str)` narrows an `Any` to `Any & str`, and `a.upper` is then
/// `Any` and the method of `str`. The tests `hasattr(a, "x")` and `callable(a)`
/// tell what `a` has, and not its type.
fn known_part<'db>(db: &'db dyn Db, ty: Type<'db>) -> Type<'db> {
    let Type::Intersection(i) = ty else {
        return ty;
    };
    let (dynamic, known): (Vec<_>, Vec<_>) =
        (i.iter_positive(db)).partition(|ty| ty.is_dynamic() || is_structural_test(db, *ty));
    match (known.as_slice(), dynamic.as_slice()) {
        ([one], [_, ..]) | ([], [one, _, ..]) => *one,
        _ => ty,
    }
}

/// Returns `true` if `ty` is the type that `hasattr(x, "name")` or `callable(x)`
/// gives to an `x` of the type `object`, `false` otherwise. The type of the
/// second is a `Callable[..., object]`, which tells no parameter of the value.
fn is_structural_test<'db>(db: &'db dyn Db, ty: Type<'db>) -> bool {
    match ty {
        Type::ProtocolInstance(protocol) => protocol.class_origin(db).is_none(),
        Type::Callable(callable) => (callable.signatures(db).iter()).all(|sig| {
            let params = sig.parameters();
            params.is_top() || params.is_fully_gradual()
        }),
        _ => false,
    }
}

/// The type variable other than `Self` among the positive elements of
/// `intersection`, if it has one.
fn positive_typevar<'db>(
    db: &'db dyn Db,
    intersection: IntersectionType<'db>,
) -> Option<BoundTypeVarInstance<'db>> {
    intersection.iter_positive(db).find_map(|ty| match ty {
        Type::TypeVar(tv) if !tv.typevar(db).is_self(db) => Some(tv),
        _ => None,
    })
}

fn typevar_shape(db: &dyn Db, tv: BoundTypeVarInstance<'_>, upper_bound: Shape) -> Shape {
    let typevar = tv.typevar(db);
    Shape::TypeVar(TypeVarShape {
        name: typevar.name(db).to_string(),
        file: typevar.definition(db).map(|def| def.file(db)),
        upper_bound: Box::new(upper_bound),
    })
}

fn shape<'db>(db: &'db dyn Db, env: &ProgramEnvironment<'db>, ty: Type<'db>) -> Shape {
    shape_within(db, env, ty, false)
}

/// The shape of `ty`, which is inside the value of a recursive alias when
/// `in_recursive_alias`. A recursive alias has no end, so one inside another,
/// or inside itself, is [`Shape::Any`]. The checker gives each expression that
/// reads a value of it a type of its own, whose shape goes one level more.
fn shape_within<'db>(
    db: &'db dyn Db,
    env: &ProgramEnvironment<'db>,
    ty: Type<'db>,
    in_recursive_alias: bool,
) -> Shape {
    let shape = |ty| shape_within(db, env, ty, in_recursive_alias);
    match ty {
        ty if is_structural_test(db, ty) => Shape::Any,
        Type::LiteralValue(lit) => match lit.kind() {
            LiteralValueTypeKind::Int(i) => Shape::IntLit(i.as_i64()),
            LiteralValueTypeKind::Bool(b) => Shape::BoolLit(b),
            LiteralValueTypeKind::String(s) => Shape::StrLit(s.value(db).to_string()),
            LiteralValueTypeKind::LiteralString => Shape::Str,
            LiteralValueTypeKind::Enum(e) => {
                Shape::EnumMember(class_id(db, e.enum_class(db)), e.name(db).to_string())
            }
            LiteralValueTypeKind::Bytes(_) => Shape::Other("bytes".into()),
        },
        Type::NominalInstance(inst) => {
            let class = inst.class(db, env);
            let args: Vec<Shape> = match class {
                ClassType::Generic(alias) => alias
                    .specialization(db)
                    .types(db)
                    .iter()
                    .map(|t| shape(*t))
                    .collect(),
                ClassType::NonGeneric(_) => Vec::new(),
            };
            let arg = |i: usize| Box::new(args.get(i).cloned().unwrap_or(Shape::Any));
            match class.known(db) {
                Some(KnownClass::Int) => Shape::Int,
                Some(KnownClass::Float) => Shape::Float,
                Some(KnownClass::Bool) => Shape::Bool,
                Some(KnownClass::Str) => Shape::Str,
                Some(KnownClass::NoneType) => Shape::None,
                Some(KnownClass::List) => Shape::List(arg(0)),
                Some(KnownClass::Set) => Shape::Set(arg(0)),
                Some(KnownClass::Dict) => Shape::Dict(arg(0), arg(1)),
                Some(KnownClass::Tuple) => match inst.tuple_spec(db, env) {
                    Some(spec) => match spec.as_fixed_length() {
                        Some(fixed) => {
                            Shape::Tuple(fixed.all_elements().iter().map(|t| shape(*t)).collect())
                        }
                        None => Shape::TupleOf(arg(0)),
                    },
                    None => Shape::TupleOf(arg(0)),
                },
                _ => Shape::Instance(class_id(db, class.class_literal(db)), args),
            }
        }
        // A `range` whose emptiness the checker knows is an instance of
        // `range`.
        Type::KnownInstance(known @ KnownInstanceType::Range { .. }) => {
            shape(known.instance_fallback(db, env))
        }
        // An instance of a protocol of a class, as `Iterator[int]`, has the
        // class and the type arguments of the class.
        Type::ProtocolInstance(protocol) => match protocol.class_origin(db) {
            Some(class) => {
                let args = match *class {
                    ClassType::Generic(alias) => alias
                        .specialization(db)
                        .types(db)
                        .iter()
                        .map(|t| shape(*t))
                        .collect(),
                    ClassType::NonGeneric(_) => Vec::new(),
                };
                Shape::Instance(class_id(db, class.class_literal(db)), args)
            }
            None => Shape::Other(ty.display(db, env).to_string()),
        },
        Type::Union(u) if u.known(db) == Some(KnownUnion::Float) => Shape::Float,
        Type::Union(u) => Shape::Union(u.elements(db).iter().map(|t| shape(*t)).collect()),
        // A test such as `isinstance(x, str)` narrows a type variable to
        // `T & str` or `T & ~str`, which is the variable with a narrower
        // bound.
        Type::Intersection(i) if let Some(tv) = positive_typevar(db, i) => {
            let upper_bound = match i.with_expanded_typevars_and_newtypes(db, env) {
                // Only `object` has no positive part.
                Type::Intersection(bound) if bound.positive(db).is_empty() => {
                    shape(KnownClass::Object.to_instance(db, env))
                }
                bound => shape(bound),
            };
            typevar_shape(db, tv, upper_bound)
        }
        // A test such as `x == 0` narrows `int` to `int & ~Literal[0]`. The
        // negative part only removes values, so the value keeps its shape.
        Type::Intersection(i) => match known_part(db, ty) {
            Type::Intersection(_) => match i.positive(db).iter().collect::<Vec<_>>().as_slice() {
                [one] => shape(**one),
                _ => Shape::Other(ty.display(db, env).to_string()),
            },
            one => shape(one),
        },
        Type::ClassLiteral(c) => Shape::Class(class_id(db, c)),
        Type::GenericAlias(a) => Shape::Class(class_id(db, ClassLiteral::Static(a.origin(db)))),
        // `type[Self]` takes the bound of `Self`, the class of the method.
        Type::SubclassOf(s) => match s.subclass_of().into_class(db, env) {
            Some(class) => Shape::SubclassOf(class_id(db, class.class_literal(db))),
            None => Shape::Other(ty.display(db, env).to_string()),
        },
        Type::FunctionLiteral(f) => {
            Shape::Function(def_id(db, f.definition(db), f.name(db).as_str()))
        }
        Type::BoundMethod(m) => match m.function(db) {
            Some(f) => Shape::BoundMethod(
                Box::new(shape(m.self_instance(db))),
                def_id(db, f.definition(db), f.name(db).as_str()),
            ),
            // The type of an attribute keeps the signature of the method that
            // an assignment gives it, and not the function.
            None => match m.into_callable_type(db) {
                Some(callable) => shape(Type::Callable(callable)),
                None => Shape::Other(ty.display(db, env).to_string()),
            },
        },
        Type::Callable(c) => {
            let sigs: Vec<_> = c.signatures(db).iter().collect();
            let callable = match sigs.as_slice() {
                [sig] => Some(signature_shape(db, &shape, sig)),
                sigs => overloads_shape(db, env, &shape, sigs),
            };
            callable.unwrap_or_else(|| Shape::Other(ty.display(db, env).to_string()))
        }
        Type::TypeVar(tv) => {
            let upper_bound = match tv.require_bound_or_constraints(db, env) {
                TypeVarBoundOrConstraints::UpperBound(bound) => shape(bound),
                TypeVarBoundOrConstraints::Constraints(constraints) => Shape::Union(
                    (constraints.elements(db).iter())
                        .map(|t| shape(*t))
                        .collect(),
                ),
            };
            // `Self` is the class of the method.
            if tv.typevar(db).is_self(db) {
                return upper_bound;
            }
            typevar_shape(db, tv, upper_bound)
        }
        Type::ModuleLiteral(_) => Shape::Module(ty.display(db, env).to_string()),
        Type::KnownInstance(
            KnownInstanceType::TypeAliasType(_)
            | KnownInstanceType::UnionType(_)
            | KnownInstanceType::NewType(_)
            | KnownInstanceType::TypeVar(_)
            | KnownInstanceType::Literal(_)
            | KnownInstanceType::Annotated(_)
            | KnownInstanceType::TypeGenericAlias(_)
            | KnownInstanceType::Callable(_)
            | KnownInstanceType::LiteralStringAlias(_),
        ) => Shape::TypeForm,
        Type::NewTypeInstance(newtype) => shape(newtype.concrete_base_type(db)),
        // An alias keeps the union it names, so `type Number = int | float` stays a union where
        // the annotation `float` gives `Shape::Float`.
        Type::TypeAlias(alias) => {
            let recursive = alias.is_recursive(db);
            if recursive && in_recursive_alias {
                return Shape::Any;
            }
            let shape = |ty| shape_within(db, env, ty, in_recursive_alias || recursive);
            match alias.value_type(db) {
                Type::Union(u) => Shape::Union(u.elements(db).iter().map(|t| shape(*t)).collect()),
                value => shape(value),
            }
        }
        // A `TypedDict` is a `dict` when the program runs. Its keys are `str`,
        // and each key has a value of its own type.
        Type::TypedDict(_) => Shape::Dict(
            Box::new(Shape::Str),
            Box::new(shape(KnownClass::Object.to_instance(db, env))),
        ),
        Type::Never => Shape::Never,
        Type::Dynamic(_) => Shape::Any,
        _ => Shape::Other(ty.display(db, env).to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::tests::TestDbBuilder;
    use ruff_db::files::system_path_to_file;
    use ruff_db::parsed::parsed_module;
    use ruff_python_ast::visitor::source_order::{self, SourceOrderVisitor};
    use ty_python_core::ProgramFile;

    fn with_model(source: &str, f: impl FnOnce(&SemanticModel<'_>, &ast::ModModule)) {
        let db = TestDbBuilder::new()
            .with_file("/src/main.py", source)
            .build()
            .unwrap();
        let file = system_path_to_file(&db, "/src/main.py").unwrap();
        let file = ProgramFile::new(&db, file, db.program_environment().program(&db));
        let module = parsed_module(&db, file.python_file(&db)).load(&db);
        let model = SemanticModel::new(&db, file);
        f(&model, module.syntax());
    }

    /// The shape of every name `x` that the program reads, in order.
    fn shapes_of(source: &str, name: &str) -> Vec<Shape> {
        struct Names<'a, 'm> {
            model: &'a SemanticModel<'m>,
            name: &'a str,
            found: Vec<Shape>,
        }
        impl<'a> SourceOrderVisitor<'a> for Names<'_, '_> {
            fn visit_expr(&mut self, expr: &'a ast::Expr) {
                if let ast::Expr::Name(n) = expr
                    && n.id.as_str() == self.name
                    && n.ctx.is_load()
                {
                    self.found.push(expr_shape(self.model, expr).unwrap());
                }
                source_order::walk_expr(self, expr);
            }
        }
        let mut found = Vec::new();
        with_model(source, |model, module| {
            let mut names = Names {
                model,
                name,
                found: Vec::new(),
            };
            names.visit_body(&module.body);
            found = names.found;
        });
        found
    }

    fn class_def<'a>(module: &'a ast::ModModule, name: &str) -> &'a ast::StmtClassDef {
        module
            .body
            .iter()
            .find_map(|s| s.as_class_def_stmt().filter(|c| c.name.as_str() == name))
            .unwrap()
    }

    #[test]
    fn an_attribute_with_a_bound_method_has_the_shape_of_a_callable() {
        let source = "\
class C:
    def m(self, x: str, n: int) -> bool: ...
    def __init__(self, xs: list[str]) -> None:
        self.f = self.m
        self.g = xs.append
";
        with_model(source, |model, module| {
            let info = class_info(model, class_def(module, "C")).unwrap();
            let shapes: Vec<_> = (info.instance_attributes.iter())
                .map(|field| (field.name.as_str(), field.shape.clone()))
                .collect();
            let callable = |params: &[Shape], ret, defaults| {
                Shape::Callable(params.to_vec(), Box::new(ret), defaults)
            };
            assert_eq!(
                shapes,
                [
                    ("f", callable(&[Shape::Str, Shape::Int], Shape::Bool, 0)),
                    ("g", callable(&[Shape::Str], Shape::None, 0)),
                ]
            );
        });
    }

    #[test]
    fn a_class_satisfies_a_protocol_with_its_methods() {
        let source = "\
from typing import Protocol
class Writer(Protocol):
    def write(self, s: str, /) -> object: ...
class Buf:
    def write(self, s: str) -> None: ...
class Count:
    def write(self, n: int) -> None: ...
class Other:
    pass
";
        with_model(source, |model, module| {
            let writer = class_def(module, "Writer");
            assert!(satisfies(
                (model, class_def(module, "Buf")),
                (model, writer)
            ));
            assert!(!satisfies(
                (model, class_def(module, "Count")),
                (model, writer)
            ));
            assert!(!satisfies(
                (model, class_def(module, "Other")),
                (model, writer)
            ));
            assert!(!builtin_satisfies(model, writer));
        });
    }

    #[test]
    fn a_class_satisfies_a_protocol_of_another_file() {
        let db = TestDbBuilder::new()
            .with_file(
                "/src/shapes.py",
                "\
from typing import Protocol
class A:
    pass
class P(Protocol):
    def f(self) -> A: ...
class Q(Protocol):
    def f(self, c: object, /) -> A: ...
",
            )
            .with_file(
                "/src/main.py",
                "\
import shapes
class C:
    def f(self) -> shapes.A: ...
",
            )
            .build()
            .unwrap();
        let program = db.program_environment().program(&db);
        let [shapes, main] = ["/src/shapes.py", "/src/main.py"].map(|path| {
            let file = system_path_to_file(&db, path).unwrap();
            ProgramFile::new(&db, file, program)
        });
        let parsed = [shapes, main].map(|file| parsed_module(&db, file.python_file(&db)).load(&db));
        let shapes_model = SemanticModel::new(&db, shapes);
        let main_model = SemanticModel::new(&db, main);
        let c = (&main_model, class_def(parsed[1].syntax(), "C"));
        let p = (&shapes_model, class_def(parsed[0].syntax(), "P"));
        let q = (&shapes_model, class_def(parsed[0].syntax(), "Q"));
        assert!(satisfies(c, p));
        assert!(!satisfies(c, q));
        assert!(!class_object_satisfies(c, p));
    }

    #[test]
    fn a_class_object_satisfies_a_protocol_with_the_methods_of_its_class() {
        let source = "\
from typing import Protocol
class A:
    def f(self) -> int: ...
class P(Protocol):
    def f(self, x: A, /) -> int: ...
class Q(Protocol):
    def f(self) -> int: ...
";
        with_model(source, |model, module| {
            let a = class_def(module, "A");
            assert!(class_object_satisfies(
                (model, a),
                (model, class_def(module, "P"))
            ));
            assert!(!class_object_satisfies(
                (model, a),
                (model, class_def(module, "Q"))
            ));
            assert!(satisfies((model, a), (model, class_def(module, "Q"))));
        });
    }

    #[test]
    fn a_builtin_class_satisfies_a_protocol_with_its_methods() {
        let source = "\
from typing import Protocol
class Upper(Protocol):
    def upper(self) -> str: ...
class Append(Protocol):
    def append(self, x: int, /) -> None: ...
class Mro(Protocol):
    def mro(self) -> list[type]: ...
class Count(Protocol):
    def count(self, x: int, /) -> int: ...
";
        with_model(source, |model, module| {
            assert!(builtin_satisfies(model, class_def(module, "Upper")));
            assert!(builtin_satisfies(model, class_def(module, "Append")));
            assert!(builtin_satisfies(model, class_def(module, "Mro")));
            assert!(builtin_satisfies(model, class_def(module, "Count")));
        });
    }

    #[test]
    fn builtin_shapes() {
        let source = "\
def f(i: int, x: float, b: bool, s: str, n: None) -> None:
    i; x; b; s; n
";
        assert_eq!(shapes_of(source, "i"), [Shape::Int]);
        assert_eq!(shapes_of(source, "x"), [Shape::Float]);
        assert_eq!(shapes_of(source, "b"), [Shape::Bool]);
        assert_eq!(shapes_of(source, "s"), [Shape::Str]);
        assert_eq!(shapes_of(source, "n"), [Shape::None]);
    }

    #[test]
    fn a_type_variable_has_its_upper_bound_and_its_file() {
        let source = "\
from typing import TypeVar
S = TypeVar(\"S\", bound=str)

class A: ...

def f[T, B: A, C: (int, str)](t: T, b: B, c: C) -> None:
    t; b; c

def g(s: S) -> None:
    s
";
        let var = |name| {
            let shapes = shapes_of(source, name);
            let [Shape::TypeVar(var)] = shapes.as_slice() else {
                panic!("{shapes:?}")
            };
            assert_eq!(var.name, name.to_uppercase());
            assert!(var.file.is_some());
            (*var.upper_bound).clone()
        };
        assert!(
            matches!(var("t"), Shape::Instance(class, _) if class.known == Some(KnownClass::Object))
        );
        assert!(matches!(var("b"), Shape::Instance(class, _) if class.name == "A"));
        assert_eq!(var("c"), Shape::Union(vec![Shape::Int, Shape::Str]));
        assert_eq!(var("s"), Shape::Str);
    }

    #[test]
    fn two_values_of_one_type_variable_share_its_constraints() {
        struct Pairs<'a, 'm> {
            model: &'a SemanticModel<'m>,
            found: Vec<Option<Vec<Shape>>>,
        }
        impl<'a> SourceOrderVisitor<'a> for Pairs<'_, '_> {
            fn visit_expr(&mut self, expr: &'a ast::Expr) {
                if let ast::Expr::List(list) = expr
                    && let [left, right] = list.elts.as_slice()
                {
                    self.found.push(shared_constraints(self.model, left, right));
                }
                source_order::walk_expr(self, expr);
            }
        }
        // The two `T` are two variables.
        let source = "\
def f[T: (int, str), U: (int, str), B: int | str](a: T, b: T, c: U, d: B) -> None:
    [a, b]; [a, c]; [d, d]; [a, 1]
    def g[T: (int, str)](e: T) -> None:
        [a, e]; [e, e]
";
        with_model(source, |model, module| {
            let mut pairs = Pairs {
                model,
                found: Vec::new(),
            };
            pairs.visit_body(&module.body);
            let both = || Some(vec![Shape::Int, Shape::Str]);
            assert_eq!(pairs.found, [both(), None, None, None, None, both()]);
        });
    }

    #[test]
    fn a_test_narrows_the_bound_of_a_type_variable() {
        let source = "\
class A: ...

def f[T: A | str](x: T) -> None:
    if isinstance(x, str):
        x
    else:
        x

def g[T](y: T) -> None:
    if isinstance(y, A):
        y
    elif y is not None:
        y
";
        let bounds = |name| -> Vec<Shape> {
            (shapes_of(source, name).into_iter())
                .filter_map(|shape| match shape {
                    Shape::TypeVar(var) => Some(*var.upper_bound),
                    _ => None,
                })
                .collect()
        };
        let is =
            |shape: &Shape, name| matches!(shape, Shape::Instance(class, _) if class.name == name);
        let x = bounds("x");
        assert_eq!(x.len(), 3, "{x:?}");
        assert_eq!(x[1], Shape::Str);
        assert!(is(&x[2], "A"), "{x:?}");
        let y = bounds("y");
        assert_eq!(y.len(), 4, "{y:?}");
        assert!(is(&y[1], "A") && is(&y[3], "object"), "{y:?}");
    }

    #[test]
    fn a_lambda_counts_its_parameters_with_defaults() {
        let source = "\
f = lambda x, k=2: x * k
f
";
        let shapes = shapes_of(source, "f");
        let [Shape::Callable(params, _, defaults)] = shapes.as_slice() else {
            panic!("a callable");
        };
        assert_eq!((params.len(), *defaults), (2, 1));
    }

    #[test]
    fn a_callable_that_binds_when_it_runs_has_a_shape_of_its_own() {
        let source = "\
class A:
    def m(self, x: int = 0) -> int: ...
    def k(self, *, x: int) -> int: ...
    def p(self, x: int) -> int: ...
def f(*xs: int) -> int: ...
def g(a: int, **kw: int) -> int: ...
fs = [f]
gs = [g]
ms = [A().m]
ks = [A().k]
ps = [A().p]
fs; gs; ms; ks; ps
";
        let list = Shape::List(Box::new(Shape::RunTimeCallable));
        assert_eq!(shapes_of(source, "fs").last(), Some(&list));
        assert_eq!(shapes_of(source, "gs").last(), Some(&list));
        assert_eq!(shapes_of(source, "ms").last(), Some(&list));
        assert_eq!(shapes_of(source, "ks").last(), Some(&list));
        assert_ne!(shapes_of(source, "ps").last(), Some(&list));
    }

    #[test]
    fn int_or_float_is_float() {
        let source = "\
def f(x: float, y: int | float) -> None:
    x; y
";
        assert_eq!(shapes_of(source, "x"), [Shape::Float]);
        assert_eq!(shapes_of(source, "y"), [Shape::Float]);
    }

    #[test]
    fn an_alias_of_int_or_float_is_a_union() {
        let source = "\
type Number = int | float

def f(a: Number) -> None:
    a
    if isinstance(a, int):
        a
    else:
        a
";
        assert_eq!(
            shapes_of(source, "a"),
            [
                Shape::Union(vec![Shape::Int, Shape::Float]),
                Shape::Union(vec![Shape::Int, Shape::Float]),
                Shape::Int,
                Shape::Float
            ]
        );
    }

    #[test]
    fn a_typed_dict_is_a_dict_of_objects() {
        let source = "\
from typing import TypedDict

class Movie(TypedDict):
    name: str
    year: int

def f(m: Movie) -> None:
    m
";
        let shapes = shapes_of(source, "m");
        let [Shape::Dict(key, value)] = shapes.as_slice() else {
            panic!("{shapes:?}")
        };
        assert_eq!(**key, Shape::Str);
        assert!(
            matches!(&**value, Shape::Instance(class, _) if class.known == Some(KnownClass::Object))
        );
    }

    #[test]
    fn literals() {
        assert_eq!(shapes_of("a = 3\na", "a"), [Shape::IntLit(3)]);
        assert_eq!(shapes_of("a = 'x'\na", "a"), [Shape::StrLit("x".into())]);
        assert_eq!(shapes_of("a = True\na", "a"), [Shape::BoolLit(true)]);
    }

    #[test]
    fn narrowing_removes_none() {
        let source = "\
def f(r: int | None) -> int:
    if r is None:
        return 0
    return r
";
        assert_eq!(
            shapes_of(source, "r"),
            [Shape::Union(vec![Shape::Int, Shape::None]), Shape::Int]
        );
    }

    #[test]
    fn a_test_gives_the_shape_of_a_dynamic_value() {
        let source = "
from typing import Any

def f(x: Any, y) -> None:
    if isinstance(x, int):
        x
    if not isinstance(x, int):
        x
    if isinstance(x, list):
        x
    if isinstance(y, str):
        y
";
        assert_eq!(
            shapes_of(source, "x"),
            [
                Shape::Any,
                Shape::Int,
                Shape::Any,
                Shape::Any,
                Shape::Any,
                Shape::List(Box::new(Shape::Any)),
            ]
        );
        assert_eq!(shapes_of(source, "y"), [Shape::Any, Shape::Str]);
    }

    #[test]
    fn a_test_of_an_attribute_or_of_a_call_leaves_the_type_of_the_value() {
        let source = "
from typing import Any

class A:
    k: int = 1

def f(x: Any, y: object, z: A, w: int | str) -> None:
    if hasattr(x, 'n'):
        x
    if callable(x):
        x
    if hasattr(y, 'n'):
        y
    if hasattr(y, 'n') and hasattr(y, 'm'):
        y
    if callable(y):
        y
    if hasattr(z, 'n'):
        z
    if callable(z):
        z
    if hasattr(w, 'n'):
        w
";
        assert_eq!(shapes_of(source, "x"), vec![Shape::Any; 4]);
        let object = shapes_of(source, "y").remove(0);
        assert_eq!(
            shapes_of(source, "y"),
            [
                object.clone(),
                Shape::Any,
                object.clone(),
                Shape::Any,
                Shape::Any,
                object,
                Shape::Any,
            ]
        );
        let class = shapes_of(source, "z").remove(0);
        assert_eq!(shapes_of(source, "z"), vec![class; 4]);
        let numbers = Shape::Union(vec![Shape::Int, Shape::Str]);
        assert_eq!(shapes_of(source, "w"), [numbers.clone(), numbers]);
    }

    #[test]
    fn an_attribute_that_only_a_test_tells() {
        let source = "
class A:
    k: int = 1

def f(y: object, z: A, w: A | int) -> None:
    if hasattr(y, 'n'):
        y.n
    if hasattr(z, 'n'):
        z.n
        z.k
    if hasattr(z, 'k'):
        z.k
    if hasattr(w, 'n'):
        w.n
    if hasattr(w, 'k'):
        w.k
";
        with_model(source, |model, module| {
            let def = module.body[1].as_function_def_stmt().unwrap();
            let tested: Vec<bool> = (def.body.iter())
                .flat_map(|stmt| &stmt.as_if_stmt().unwrap().body)
                .map(|stmt| {
                    let value = &stmt.as_expr_stmt().unwrap().value;
                    is_tested_attribute(model, value.as_attribute_expr().unwrap())
                })
                .collect();
            assert_eq!(tested, [true, true, false, false, true, true]);
        });
    }

    #[test]
    fn narrowing_by_equality_keeps_the_shape() {
        let source = "\
def f(r: int | None, s: str) -> int:
    if r is None:
        return 0
    if r == 0 or s == '':
        raise ValueError
    r; s
    return r
";
        assert_eq!(
            shapes_of(source, "r"),
            [
                Shape::Union(vec![Shape::Int, Shape::None]),
                Shape::Int,
                Shape::Int,
                Shape::Int
            ]
        );
        assert_eq!(shapes_of(source, "s"), [Shape::Str, Shape::Str]);
    }

    #[test]
    fn containers() {
        let source = "\
def f(a: list[int], b: dict[str, int], c: tuple[int, str], d: tuple[int, ...]) -> None:
    a; b; c; d
";
        assert_eq!(shapes_of(source, "a"), [Shape::List(Box::new(Shape::Int))]);
        assert_eq!(
            shapes_of(source, "b"),
            [Shape::Dict(Box::new(Shape::Str), Box::new(Shape::Int))]
        );
        assert_eq!(
            shapes_of(source, "c"),
            [Shape::Tuple(vec![Shape::Int, Shape::Str])]
        );
        assert_eq!(
            shapes_of(source, "d"),
            [Shape::TupleOf(Box::new(Shape::Int))]
        );
    }

    #[test]
    fn user_class_is_named_by_definition() {
        let source = "\
class P: ...
def f(p: P, ps: list[P]) -> None:
    p; ps
";
        let [Shape::Instance(p, args)] = <[Shape; 1]>::try_from(shapes_of(source, "p")).unwrap()
        else {
            panic!()
        };
        assert_eq!(p.name, "P");
        assert!(args.is_empty());
        assert_eq!(
            shapes_of(source, "ps"),
            [Shape::List(Box::new(Shape::Instance(p, vec![])))]
        );
    }

    #[test]
    fn class_with_inheritance() {
        let source = "\
class A:
    def __init__(self, x: int) -> None:
        self.x = x
    def f(self) -> int:
        return self.x
class B(A):
    def __init__(self, x: int, y: int) -> None:
        super().__init__(x)
        self.y = y
    def f(self) -> int:
        return self.y
";
        with_model(source, |model, module| {
            let info = class_info(model, class_def(module, "B")).unwrap();
            let mro: Vec<_> = info.mro.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(mro, ["B", "A", "object"]);
            assert_eq!(info.mro[2].known, Some(KnownClass::Object));
            let f = info.methods.iter().find(|m| m.name == "f").unwrap();
            assert_eq!(f.overrides.as_ref().unwrap().name, "A");
            let attrs: Vec<_> = info
                .instance_attributes
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            assert_eq!(attrs, ["y"]);
        });
    }

    #[test]
    fn dataclass_fields_and_match_args() {
        let source = "\
from dataclasses import dataclass
@dataclass
class P:
    x: int
    y: float = 0.0
";
        with_model(source, |model, module| {
            let info = class_info(model, class_def(module, "P")).unwrap();
            let fields = info.dataclass_fields.unwrap();
            let fields: Vec<_> = fields
                .iter()
                .map(|f| (f.name.as_str(), f.shape.clone(), f.has_default))
                .collect();
            assert_eq!(
                fields,
                [("x", Shape::Int, false), ("y", Shape::Float, true)]
            );
            assert_eq!(info.match_args.unwrap(), ["x", "y"]);
        });
    }

    #[test]
    fn enum_members() {
        let source = "\
from enum import Enum
class Cor(Enum):
    AZUL = 1
    VERDE = 2
c = Cor.VERDE
c
";
        with_model(source, |model, module| {
            let info = class_info(model, class_def(module, "Cor")).unwrap();
            assert_eq!(
                info.enum_members.unwrap(),
                [
                    ("AZUL".to_string(), Shape::IntLit(1)),
                    ("VERDE".to_string(), Shape::IntLit(2))
                ]
            );
        });
        let [Shape::EnumMember(class, member)] =
            <[Shape; 1]>::try_from(shapes_of(source, "c")).unwrap()
        else {
            panic!()
        };
        assert_eq!((class.name.as_str(), member.as_str()), ("Cor", "VERDE"));
    }

    #[test]
    fn function_signature() {
        let source = "def f(a: int, b: str = 'x') -> list[int]: ...";
        with_model(source, |model, module| {
            let def = module.body[0].as_function_def_stmt().unwrap();
            let info = function_info(model, def).unwrap();
            let params: Vec<_> = info
                .params
                .iter()
                .map(|p| (p.name.as_str(), p.shape.clone(), p.has_default))
                .collect();
            assert_eq!(params, [("a", Shape::Int, false), ("b", Shape::Str, true)]);
            assert_eq!(info.ret, Shape::List(Box::new(Shape::Int)));
            assert_eq!(info.id.name, "f");
        });
    }

    #[test]
    fn a_property_has_the_signature_of_its_getter_and_its_setter() {
        let source = "\
class A:
    @property
    def x(self) -> int:
        return 1
    @x.setter
    def x(self, value: str) -> None: ...
";
        with_model(source, |model, module| {
            let class = class_def(module, "A");
            let info =
                |i: usize| function_info(model, class.body[i].as_function_def_stmt().unwrap());
            let getter = info(0).unwrap();
            assert_eq!(getter.params.len(), 1);
            assert_eq!(getter.ret, Shape::Int);
            let setter = info(1).unwrap();
            assert_eq!(setter.params[1].shape, Shape::Str);
            assert_eq!(setter.ret, Shape::None);
        });
    }

    #[test]
    fn call_targets_and_bindings() {
        let source = "\
class A:
    def m(self, k: int) -> int:
        return k
def f(x: int) -> A:
    return A()
f(1).m(k=2)
";
        with_model(source, |model, module| {
            let ast::Stmt::Expr(stmt) = &module.body[2] else {
                panic!()
            };
            let outer = stmt.value.as_call_expr().unwrap();
            let Some(CallTarget::Method { class, def, .. }) = call_target(model, outer) else {
                panic!()
            };
            assert_eq!((class.name.as_str(), def.name.as_str()), ("A", "m"));
            let bindings = call_bindings(model, outer).unwrap();
            assert_eq!(bindings[0].parameter_name.as_deref(), Some("k"));
            assert_eq!(bindings[0].parameter_shape, Some(Shape::Int));

            let ast::Expr::Attribute(attr) = &*outer.func else {
                panic!()
            };
            let inner = attr.value.as_call_expr().unwrap();
            let Some(CallTarget::Function(def)) = call_target(model, inner) else {
                panic!()
            };
            assert_eq!(def.name, "f");
            assert_eq!(attribute_owner(model, attr).unwrap().name, "A");
        });
    }

    #[test]
    fn a_call_on_a_narrowed_dynamic_value_has_its_target() {
        let source = "\
from typing import Any
class A:
    def m(self, k: int) -> int:
        return k
def f(a: Any) -> None:
    if isinstance(a, A):
        a.m(k=2)
";
        with_model(source, |model, module| {
            let ast::Stmt::FunctionDef(f) = &module.body[2] else {
                panic!()
            };
            let ast::Stmt::If(test) = &f.body[0] else {
                panic!()
            };
            let ast::Stmt::Expr(stmt) = &test.body[0] else {
                panic!()
            };
            let call = stmt.value.as_call_expr().unwrap();
            let Some(CallTarget::Method { class, def, .. }) = call_target(model, call) else {
                panic!()
            };
            assert_eq!((class.name.as_str(), def.name.as_str()), ("A", "m"));
            let bindings = call_bindings(model, call).unwrap();
            assert_eq!(bindings[0].parameter_name.as_deref(), Some("k"));
            assert_eq!(bindings[0].parameter_shape, Some(Shape::Int));
            let attr = call.func.as_attribute_expr().unwrap();
            assert_eq!(attribute_owner(model, attr).unwrap().name, "A");
        });
    }

    #[test]
    fn a_class_or_a_subclass_has_a_shape_of_its_own() {
        let source = "\
class A:
    k = 1
    def __init__(self, x: int) -> None: ...
    def m(self) -> None:
        type(self)
class B(A): ...
def f(c: type[A], a: A) -> None:
    c; type(a); a.__class__
    c.k
    c(1)
";
        with_model(source, |model, module| {
            let ast::Stmt::FunctionDef(f) = &module.body[2] else {
                panic!()
            };
            let exprs: Vec<_> = f
                .body
                .iter()
                .flat_map(|stmt| match stmt {
                    ast::Stmt::Expr(e) => match &*e.value {
                        ast::Expr::Tuple(t) => t.elts.iter().collect(),
                        value => vec![value],
                    },
                    _ => panic!(),
                })
                .collect();
            for expr in &exprs[..3] {
                let Some(Shape::SubclassOf(class)) = expr_shape(model, *expr) else {
                    panic!()
                };
                assert_eq!(class.name, "A");
            }
            let ast::Expr::Attribute(attr) = exprs[3] else {
                panic!()
            };
            assert_eq!(attribute_owner(model, attr).unwrap().name, "A");
            let call = exprs[4].as_call_expr().unwrap();
            let Some(CallTarget::Other(Shape::SubclassOf(class))) = call_target(model, call) else {
                panic!()
            };
            assert_eq!(class.name, "A");
            let bindings = call_bindings(model, call).unwrap();
            assert_eq!(bindings[0].parameter_name.as_deref(), Some("x"));
            assert_eq!(bindings[0].parameter_shape, Some(Shape::Int));

            let a = class_def(module, "A");
            let ast::Stmt::FunctionDef(m) = &a.body[2] else {
                panic!()
            };
            let ast::Stmt::Expr(e) = &m.body[0] else {
                panic!()
            };
            let Some(Shape::SubclassOf(class)) = expr_shape(model, &*e.value) else {
                panic!()
            };
            assert_eq!(class.name, "A");
        });
    }

    #[test]
    fn an_overloaded_function_has_the_signature_of_its_implementation() {
        let source = "\
from typing import overload
@overload
def f(x: int) -> int: ...
@overload
def f(x: str) -> str: ...
def f(x: int | str) -> int | str:
    return x
f('a')
";
        with_model(source, |model, module| {
            let def = module.body[3].as_function_def_stmt().unwrap();
            let info = function_info(model, def).unwrap();
            let union = Shape::Union(vec![Shape::Int, Shape::Str]);
            assert_eq!(info.params[0].shape, union);
            assert_eq!(info.ret, union);
            let ast::Stmt::Expr(stmt) = &module.body[4] else {
                panic!()
            };
            let call = stmt.value.as_call_expr().unwrap();
            assert!(call_bindings(model, call).is_none());
            assert_eq!(expr_shape(model, &*stmt.value), Some(Shape::Str));
        });
    }

    #[test]
    fn an_overloaded_function_in_a_list_has_the_shape_of_its_implementation() {
        let source = "\
from typing import overload
@overload
def f(x: int) -> int: ...
@overload
def f(x: str, y: int) -> str: ...
def f(x: int | str, y: int = 0) -> int | str:
    return x
fs = [f]
fs
";
        let union = Shape::Union(vec![Shape::Int, Shape::Str]);
        let callable = Shape::Callable(vec![union.clone(), Shape::Int], Box::new(union), 1);
        assert_eq!(shapes_of(source, "fs"), [Shape::List(Box::new(callable))]);
    }

    #[test]
    fn a_recursive_alias_of_a_callable_has_a_shape() {
        let source = "\
from typing import Callable
type F = Callable[[F], int]
def f(x: F) -> None:
    x
";
        let shapes = shapes_of(source, "x");
        assert!(
            matches!(shapes.as_slice(), [Shape::Callable(_, ret, 0)] if **ret == Shape::Int),
            "{shapes:?}"
        );
    }

    #[test]
    fn overloads_with_one_shape_have_the_shape() {
        let lower = Shape::Callable(vec![Shape::Str], Box::new(Shape::Str), 0);
        assert_eq!(
            shapes_of("ms = [str.lower]\nms\n", "ms"),
            [Shape::List(Box::new(lower))]
        );
        let shapes = shapes_of("ms = [str.join, str.split]\nms\n", "ms");
        let [Shape::List(item)] = shapes.as_slice() else {
            panic!("a list");
        };
        assert!(!matches!(**item, Shape::Callable(..)), "{item:?}");
    }

    #[test]
    fn a_new_type_and_a_type_alias_have_the_shape_of_their_type() {
        let source = "\
from typing import NewType
Id = NewType('Id', int)
type Name = str | None
def f(i: Id, n: Name) -> None:
    i; n
";
        assert_eq!(shapes_of(source, "i"), [Shape::Int]);
        assert_eq!(
            shapes_of(source, "n"),
            [Shape::Union(vec![Shape::Str, Shape::None])]
        );
    }

    #[test]
    fn a_value_that_stands_for_a_type_is_a_type_form() {
        let source = "\
from typing import Literal, NewType, TypeVar
type Alias = int | str
Union = int | str
Id = NewType('Id', int)
Dir = Literal['N', 'S']
T = TypeVar('T')
Alias; Union; Id; Dir; T
";
        for name in ["Alias", "Union", "Id", "Dir", "T"] {
            assert_eq!(shapes_of(source, name), [Shape::TypeForm], "{name}");
        }
    }

    #[test]
    fn a_recursive_alias_inside_a_recursive_alias_is_any() {
        let source = "\
type Pair[X] = tuple[X, X]
type T = list[T] | Pair[int]
type A = list[B] | int
type B = dict[str, A]
type G[X] = list[G[list[X]]] | X
def f(t: T, ts: list[T], a: A, b: B, g: G[int]):
    t
    ts
    a
    b
    g
";
        let list = |item| Shape::List(Box::new(item));
        let t = Shape::Union(vec![
            list(Shape::Any),
            Shape::Tuple(vec![Shape::Int, Shape::Int]),
        ]);
        assert_eq!(shapes_of(source, "t"), std::slice::from_ref(&t));
        assert_eq!(shapes_of(source, "ts"), [list(t)]);
        let ints = Shape::Union(vec![list(Shape::Any), Shape::Int]);
        assert_eq!(shapes_of(source, "a"), std::slice::from_ref(&ints));
        let str = Box::new(Shape::Str);
        assert_eq!(
            shapes_of(source, "b"),
            [Shape::Dict(str, Box::new(Shape::Any))]
        );
        assert_eq!(shapes_of(source, "g"), [ints]);
    }

    #[test]
    fn slot_shape_is_the_declared_type() {
        let source = "\
class A: ...
class B(A): ...
q: A = B()
q = B()
";
        with_model(source, |model, module| {
            let ast::Stmt::Assign(assign) = &module.body[3] else {
                panic!()
            };
            let Some(Shape::Instance(class, _)) = slot_shape(model, &assign.targets[0]) else {
                panic!()
            };
            assert_eq!(class.name, "A");
        });
    }

    #[test]
    fn generic_function_call_is_specialized() {
        let source = "\
def first[T](xs: list[T]) -> T:
    return xs[0]
a = first([1, 2])
a
";
        assert_eq!(shapes_of(source, "a"), [Shape::Int]);
    }

    #[test]
    fn a_name_is_definitely_bound_where_every_path_binds_it() {
        let source = "\
def f() -> int: ...
x = f()
x
if x > 0:
    y = 1
y
z = 1
del z
z
while x < 3:
    w = 1
    w
";
        let mut found = Vec::new();
        with_model(source, |model, module| {
            struct Names<'a, 'm> {
                model: &'a SemanticModel<'m>,
                found: &'a mut Vec<(String, bool)>,
            }
            impl<'a> SourceOrderVisitor<'a> for Names<'_, '_> {
                fn visit_stmt(&mut self, stmt: &'a ast::Stmt) {
                    if let ast::Stmt::Expr(e) = stmt
                        && let ast::Expr::Name(n) = &*e.value
                    {
                        self.found
                            .push((n.id.to_string(), is_definitely_bound(self.model, n)));
                    }
                    source_order::walk_stmt(self, stmt);
                }
            }
            Names {
                model,
                found: &mut found,
            }
            .visit_body(&module.body);
        });
        let expected = [("x", true), ("y", false), ("z", false), ("w", true)];
        let expected: Vec<_> = expected.iter().map(|(n, b)| (n.to_string(), *b)).collect();
        assert_eq!(found, expected);
    }

    #[test]
    fn the_builtins_and_the_module_attributes_are_implicit_globals() {
        with_model("", |model, _| {
            for (name, expected) in [("len", true), ("__name__", true), ("x", false)] {
                assert_eq!(is_implicit_global(model, name), expected, "{name}");
            }
        });
    }
}
