//! A door for the random schedules of the companion: it is asked and picked for
//! as in the product, over links of the one who tries it.

use super::*;

/// Sends what the person says over the links that `link_to` finds, as the
/// plugin does over those of its machine.
pub fn add(
    app: &mut App,
    own: String,
    link_to: impl Fn(&str) -> Option<Link> + Send + Sync + 'static,
    runtime: Handle,
    patience: Duration,
) {
    super::add(app);
    let client = app.world().resource::<crate::Node>().client();
    app.insert_resource(Reach {
        own,
        client,
        link_to: Arc::new(move |id| link_to(id).map(Arc::new)),
        runtime,
        patience,
    });
}

/// As the page does when the person clicks at an agent.
pub fn pick(app: &mut App, target: Target, name: &str) {
    app.world()
        .resource::<Choice>()
        .pick(target, name.to_owned());
}
