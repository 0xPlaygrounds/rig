//! Code generation for `#[rig_tool]`.

use convert_case::{Case, Casing};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Attribute, Expr, ExprLit, GenericArgument, Lit, Meta, PathArguments, ReturnType, Type};

use crate::resolve::{CrateRefs, crate_attr_string};
use crate::tool::args::MacroArgs;
use crate::tool::classify::{has_tool_context_marker, is_tool_context_parameter};

/// Extract doc comment text from `#[doc = "..."]` attributes.
fn extract_doc_comment(attrs: &[Attribute]) -> Option<String> {
    let mut text = String::new();
    for attr in attrs {
        if attr.path().is_ident("doc")
            && let Meta::NameValue(nv) = &attr.meta
            && let Expr::Lit(ExprLit {
                lit: Lit::Str(line),
                ..
            }) = &nv.value
        {
            let line = line.value();
            text.push_str(line.strip_prefix(' ').unwrap_or(&line));
            text.push('\n');
        }
    }
    (!text.is_empty()).then(|| text.trim().to_owned())
}

/// Checks whether the final type-path segment is named `Option`.
/// Does not resolve aliases or distinguish unrelated types with that name.
fn is_option_type(ty: &Type) -> bool {
    if let Type::Path(type_path) = ty
        && let Some(segment) = type_path.path.segments.last()
    {
        return segment.ident == "Option";
    }
    false
}

fn result_types(return_type: &ReturnType) -> syn::Result<(&GenericArgument, &GenericArgument)> {
    const RESULT_TY_MSG: &str = "return type must be Result<T, E>";
    const RESULT_ARITY_MSG: &str = "expected Result<T, E> with exactly two type parameters";

    let ReturnType::Type(_, ty) = return_type else {
        return Err(syn::Error::new_spanned(
            return_type,
            "function must have a return type of Result<T, E>",
        ));
    };

    let Type::Path(type_path) = ty.as_ref() else {
        return Err(syn::Error::new_spanned(ty, RESULT_TY_MSG));
    };

    let Some(last_segment) = type_path.path.segments.last() else {
        return Err(syn::Error::new_spanned(&type_path.path, RESULT_TY_MSG));
    };

    if last_segment.ident != "Result" {
        return Err(syn::Error::new_spanned(&last_segment.ident, RESULT_TY_MSG));
    }

    let PathArguments::AngleBracketed(args) = &last_segment.arguments else {
        return Err(syn::Error::new_spanned(
            &last_segment.arguments,
            "expected angle-bracketed type parameters for Result<T, E>",
        ));
    };

    let mut types = args.args.iter();
    match (types.next(), types.next(), types.next()) {
        (Some(output), Some(error), None) => Ok((output, error)),
        _ => Err(syn::Error::new_spanned(&args.args, RESULT_ARITY_MSG)),
    }
}

pub(crate) fn expand_rig_tool(
    mut args: MacroArgs,
    mut input_fn: syn::ItemFn,
) -> syn::Result<TokenStream> {
    let refs = CrateRefs::resolve();
    let core = &refs.core;

    let fn_name = &input_fn.sig.ident;
    let fn_name_str = fn_name.to_string();
    let tool_name = args.name.as_deref().unwrap_or(&fn_name_str);
    let vis = &input_fn.vis;
    let is_async = input_fn.sig.asyncness.is_some();

    let (output_type, error_type) = result_types(&input_fn.sig.output)?;
    let struct_name = format_ident!("{}", fn_name_str.to_case(Case::Pascal));

    let tool_description = args
        .description
        .take()
        .or_else(|| extract_doc_comment(&input_fn.attrs))
        .map_or_else(
            || quote! { format!("Function to {}", #tool_name) },
            |doc| quote! { #doc.to_string() },
        );

    // Classify parameters: model-facing fields are built independently from
    // function-call arguments so the host-only ToolContext never enters the
    // generated JSON schema.
    let mut model_params = Vec::new();
    let mut field_tokens = TokenStream::new();
    let mut call_arguments = Vec::new();
    // Generated locals must not shadow the original function, even in a nested scope.
    let arguments_ident = format_ident!("args", span = Span::mixed_site());
    let context_ident = format_ident!("_context", span = Span::mixed_site());
    let mut context: Option<&syn::Ident> = None;

    for arg in &mut input_fn.sig.inputs {
        let syn::FnArg::Typed(pat_type) = arg else {
            return Err(syn::Error::new_spanned(
                &*arg,
                "tools cannot have a receiver parameter",
            ));
        };

        let explicitly_marked = has_tool_context_marker(&pat_type.attrs)?;
        let is_context = is_tool_context_parameter(&pat_type.ty, explicitly_marked, &refs)?;

        if is_context && context.is_some() {
            return Err(syn::Error::new_spanned(
                &*pat_type,
                "a tool function may have at most one `&mut ToolContext` parameter",
            ));
        }
        let syn::Pat::Ident(param) = &*pat_type.pat else {
            let message = if is_context {
                "the `ToolContext` parameter must be a plain identifier"
            } else {
                "tool parameters must use identifier patterns"
            };
            return Err(syn::Error::new_spanned(&pat_type.pat, message));
        };
        let ident = &param.ident;
        if is_context {
            context = Some(ident);
            call_arguments.push(quote! { #context_ident });
        } else {
            call_arguments.push(quote! { #arguments_ident.#ident });
            let ty = &pat_type.ty;
            let optional = is_option_type(ty);
            model_params.push((ident, optional));
            let name = ident.to_string();
            let field_doc_attr = if let Some(explicit) = args.description_for(&name) {
                quote! { #[schemars(description = #explicit)] }
            } else if let Some(doc) = extract_doc_comment(&pat_type.attrs) {
                quote! { #[doc = #doc] }
            } else {
                let default_desc = format!("Parameter {name}");
                quote! { #[schemars(description = #default_desc)] }
            };

            // Requiredness must agree between the schema and deserializer.
            let is_required = match &args.required {
                None => !optional,
                Some(required) => required.contains(ident),
            };
            // Optional schema fields need matching deserialization defaults;
            // missing Default implementations must fail at compile time.
            let serde_default = (!is_required).then(|| quote! { #[serde(default)] });

            field_tokens.extend(quote! {
                #field_doc_attr
                #serde_default
                #vis #ident: #ty,
            });
        }
        pat_type
            .attrs
            .retain(|a| !a.path().is_ident("doc") && !a.path().is_ident("rig"));
    }

    // Validate `params(...)` and `required(...)` names against the actual
    // parameter list so a typo cannot silently alter the advertised schema.
    let is_optional = |ident: &syn::Ident| {
        if context == Some(ident) {
            return Err(syn::Error::new_spanned(
                ident,
                "`ToolContext` is host-only and cannot be listed in `params(...)` or `required(...)`",
            ));
        }
        model_params
            .iter()
            .find_map(|(name, optional)| (*name == ident).then_some(*optional))
            .ok_or_else(|| {
                syn::Error::new_spanned(
                    ident,
                    format!("`{ident}` does not match any parameter of `{fn_name_str}`"),
                )
            })
    };

    for (ident, _) in &args.param_descriptions {
        is_optional(ident)?;
    }
    for ident in args.required.iter().flatten() {
        // Reject required Option fields because serde and schemars would
        // otherwise treat the field as optional despite the directive.
        if is_optional(ident)? {
            return Err(syn::Error::new_spanned(
                ident,
                "an `Option` parameter cannot be listed in `required(...)`; \
                 drop the `Option` or omit it",
            ));
        }
    }

    let params_struct_name = format_ident!("{}Parameters", struct_name);
    let static_name = format_ident!("{}", fn_name_str.to_uppercase());

    // Resolve the tool trait through core so runtime dependencies are unnecessary.
    let tool_module = quote!(#core::tool);
    let await_suffix = is_async.then(|| quote!(.await));

    // `serde`, `serde_json`, and `schemars` are portable re-exports owned by
    // `rig-core`; resolving them through the core namespace keeps generated
    // code independent of the calling crate's direct dependencies.
    let serde_crate = crate_attr_string(core, "serde");
    let schemars_crate = crate_attr_string(core, "schemars");

    Ok(quote! {
        #[derive(#core::serde::Deserialize, #core::schemars::JsonSchema)]
        #[serde(crate = #serde_crate)]
        #[schemars(crate = #schemars_crate)]
        #vis struct #params_struct_name {
            #field_tokens
        }

        #input_fn

        #[derive(Default)]
        #vis struct #struct_name;

        impl #tool_module::Tool for #struct_name {
            const NAME: &'static str = #tool_name;

            type Args = #params_struct_name;
            type Output = #output_type;
            type Error = #error_type;

            fn description(&self) -> String {
                #tool_description
            }

            fn parameters(&self) -> #core::serde_json::Value {
                static SCHEMA: ::std::sync::LazyLock<#core::serde_json::Value> =
                    ::std::sync::LazyLock::new(|| {
                        let mut schema =
                            #core::schemars::schema_for!(#params_struct_name).to_value();
                        // Providers expect an explicit `required` array even
                        // when no parameter is required.
                        if let Some(object) = schema.as_object_mut() {
                            object
                                .entry("required")
                                .or_insert_with(|| #core::serde_json::Value::Array(Vec::new()));
                        }
                        schema
                    });
                ::std::clone::Clone::clone(&*SCHEMA)
            }

            async fn call(
                &self,
                #context_ident: &mut #tool_module::ToolContext,
                #arguments_ident: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                #fn_name(#(#call_arguments),*) #await_suffix
            }
        }

        #vis static #static_name: #struct_name = #struct_name;
    })
}
