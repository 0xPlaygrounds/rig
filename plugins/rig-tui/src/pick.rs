//! Pickers and questions over the transcript.

use std::collections::{HashMap, VecDeque};

use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use rig_core::conversation::pairing::safe_start;
use rig_core::conversation::{self, Aside, Author, MessageId, TURN, TurnEnd, TurnRecord};
use rig_core::json_utils::json_len;
use rig_core::message::{AssistantContent, Message, ToolResultContent, UserContent};
use rig_ecs::stage::{Effect, ForAgent, Outcome, Settled, SupersededBy};
use rig_harness::ask::Ask;
use rig_harness::pick::{Chosen, Highlighted, PickPreview, Picker, TickBox, Ticked};
use rig_tools::shorten;
use unicode_width::UnicodeWidthStr;

use ratatui::layout::Constraint;

use super::editor::{Editor, MainEditor};
use super::pane::{TranscriptPane, TranscriptSource};
use super::panel::{PanelCanvas, Placement, TuiPanel};
use super::view::TuiView;
use super::view::{ItemRow, ScrollTo, TranscriptItem, TranscriptSlot};

/// Lines a page key moves.
const PAGE: usize = 10;

/// About how much of a conversation a preview lays out, in bytes of what
/// its messages draw: a few screens, laid out in tens of milliseconds.
const PREVIEW_BYTES: usize = 64 * 1024;

/// On a [`Picker`] or an [`Ask`]: keys of its own in the view's choice
/// list, found before the view's own. A plain character's binding works
/// while a choice row is selected and nothing is typed; once the user
/// types, or selects the typed-answer row, characters type.
///
/// ```
/// use rig_tui::crossterm::event::KeyCode;
/// use rig_tui::{ChoiceAction, ChoiceKeys};
///
/// let keys = ChoiceKeys(vec![
///     (KeyCode::Char(' '), ChoiceAction::Tick),
///     (KeyCode::Char('a'), ChoiceAction::TickAll),
///     (KeyCode::Char('n'), ChoiceAction::TickNone),
///     (KeyCode::Char('e'), ChoiceAction::More),
/// ]);
/// # drop(keys);
/// ```
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct ChoiceKeys(pub Vec<(KeyCode, ChoiceAction)>);

/// What a key of [`ChoiceKeys`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceAction {
    /// Ticks or unticks the selected item, staying on it.
    Tick,
    /// Ticks every item shown, in a list that takes several.
    TickAll,
    /// Unticks every item.
    TickNone,
    /// Shows or hides what the selected choice says beyond its label
    /// ([`Choice::more`](rig_harness::ask::Choice::more), or a [`Picker`]
    /// item's [`more`](rig_harness::pick::PickItem::more), else its
    /// detail).
    More,
    /// What Enter does.
    Answer,
    /// What Esc does.
    Close,
}

/// What the user did in the [`Picker`] or [`Ask`] the view shows, on its
/// entity while shown: the filter or answer typed, the row selected and
/// what is ticked. The view shows every agent's and plugin's, one at a
/// time, in the order they came. A new `Picker` on the entity refills the
/// list and keeps all three (the selected row found again by its command,
/// else its label). A question superseded by another (`SupersededBy`)
/// hands them to its successor, by choice id. The item highlighted is
/// [`Highlighted`] on the entity, and a [`PickPreview`] there is drawn
/// beside the list.
///
/// Keys:
/// - **Tab** ticks the selected row in one that takes several (or the
///   choice a typed note goes with). Once anything is ticked, Enter
///   answers exactly the ticked rows.
/// - **Right** and **Left** show and hide a choice's or an item's
///   [`more`](rig_harness::ask::Choice::more). In a picker with a tree
///   ([`PickItem::parent`](rig_harness::pick::PickItem::parent)) they open
///   and close the selected branch instead, and Left on an item goes up to
///   its branch. Branches start folded; what is typed finds items in folded
///   ones and shows them under their branch.
/// - Ticking a branch switches it over its items: one with every item on,
///   or some (`[~]`), turns off, keeping its items' ticks; one off turns
///   back on; one on whose items are all off turns each of them on.
/// - **Shift+Up** and **Shift+Down** scroll a long body; **PageUp** and
///   **PageDown** page the list. A picker adds keys with [`ChoiceKeys`].
/// - A question with initial text or a multi-line answer is answered in
///   the input; Esc refuses it and brings the draft back.
/// - An [`Ask::inline`] question waits in a strip above the input:
///   Alt+1 to Alt+9 pick, and Alt+0 dismisses.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct PickerInput {
    /// What is typed.
    pub(crate) filter: String,
    /// The selected position among the visible rows.
    pub(crate) selected: usize,
    /// The positions of the items ticked, in a choice of several, in list
    /// order.
    pub(crate) ticked: Vec<usize>,
    /// The body's first row shown, which drawing keeps within the body.
    pub(crate) scroll: usize,
    /// Whether this question is answered in the input rather than over the
    /// transcript.
    pub(crate) in_input: bool,
    /// Whether what the selected choice says beyond its label is shown in
    /// place of the body.
    pub(crate) more: bool,
    /// Whether ticks are in play: an item started ticked, or the user
    /// ticked or unticked one. Enter then answers exactly the ticked.
    pub(crate) touched: bool,
    /// The item highlighted last, by its position, its command (a choice's
    /// id) and its label, which a picker filled again selects again.
    pub(crate) picked: Option<(usize, String, String)>,
    /// The positions of the branches open, in a picker with a tree.
    pub(crate) open: Vec<usize>,
    /// Each item's id and label as listed last, by which a picker filled
    /// again finds the ticked items and the open branches.
    pub(crate) listed: Vec<(String, String)>,
}

impl PickerInput {
    /// The checked positions after the most recent key, in list order.
    pub fn ticks(&self) -> &[usize] {
        &self.ticked
    }

    /// Whether it is a question answered in the input rather than over the
    /// transcript.
    pub fn in_input(&self) -> bool {
        self.in_input
    }
}

/// A picker or a question, as the view lists it.
pub(crate) struct Listing<'a> {
    pub(crate) title: &'a str,
    pub(crate) body: &'a str,
    pub(crate) items: Vec<Item<'a>>,
    pub(crate) free_text: bool,
    /// Whether what is typed is a secret, drawn hidden.
    pub(crate) secret: bool,
    /// Whether items show tick boxes, and Tab ticks them.
    pub(crate) ticks: bool,
    /// Whether several items may be ticked.
    pub(crate) multiple: bool,
    pub(crate) selected: usize,
    pub(crate) open_all: bool,
    /// For a question answered in the input, the text it starts from.
    pub(crate) edit: Option<&'a str>,
    /// Its own keys ([`ChoiceKeys`]).
    pub(crate) keys: &'a [(KeyCode, ChoiceAction)],
    /// Whether typing finds items by their more too: a picker's, such as a
    /// session's whole folder, but not a question's, where it may be a
    /// call's arguments and typing writes an answer.
    pub(crate) finds_more: bool,
}

/// An item or choice of a [`Listing`].
pub(crate) struct Item<'a> {
    /// What names it: a picker item's command, a choice's id.
    pub(crate) id: &'a str,
    pub(crate) label: &'a str,
    /// What is shown beside the label, such as a session's age.
    pub(crate) detail: Option<&'a str>,
    /// Whether it is ticked at first, in a choice of several.
    pub(crate) checked: bool,
    /// What it says beyond its label, shown when the user asks.
    pub(crate) more: Option<&'a str>,
    /// The position of the branch it sits under, in a picker with a tree.
    pub(crate) parent: Option<usize>,
}

impl Item<'_> {
    /// Its row, `width` wide: the label, shortened with `…` to end before
    /// `column`, then from `column` the detail dimmed, shortened to fit.
    pub(crate) fn line(&self, width: usize, column: usize) -> Line<'static> {
        let Some(detail) = self.detail else {
            return Line::from(shorten(self.label, width));
        };
        let label = shorten(self.label, column.saturating_sub(2));
        let gap = column.saturating_sub(label.width());
        let detail = shorten(detail, width.saturating_sub(label.width() + gap));
        Line::from(vec![
            Span::from(label),
            Span::from(" ".repeat(gap)),
            Span::from(detail).dim(),
        ])
    }
}

/// The column the details of `items` start at in rows `width` wide: the
/// one that shows the most labels whole, each counted twice, and details
/// whole, the rightmost of those. It keeps a quarter of the row for the
/// labels and a third for the details, and is never past two after the
/// widest label.
pub(crate) fn detail_column(items: &[Item<'_>], width: usize) -> usize {
    let sizes: Vec<(usize, usize)> = (items.iter())
        .filter_map(|item| Some((item.label.width(), item.detail?.width())))
        .collect();
    let widest = sizes
        .iter()
        .map(|(label, _)| label + 2)
        .max()
        .unwrap_or_default();
    let last = widest.min(width.saturating_sub(width / 3));
    let whole = |column: usize| -> usize {
        let shown = |(label, detail): &(usize, usize)| {
            2 * usize::from(label + 2 <= column)
                + usize::from(*detail <= width.saturating_sub(column))
        };
        sizes.iter().map(shown).sum()
    };
    (widest.min(width / 4)..=last)
        .max_by_key(|column| whole(*column))
        .unwrap_or(last)
}

impl Listing<'_> {
    /// What is typed, as drawn: a secret as one dot per character.
    pub(crate) fn typed(&self, filter: &str) -> String {
        match self.secret {
            true => "•".repeat(filter.chars().count()),
            false => filter.to_owned(),
        }
    }

    pub(crate) fn selection(&self, choosing: &PickerInput) -> Option<usize> {
        self.rows(choosing).get(choosing.selected)?.index()
    }

    pub(crate) fn item(&self, row: &Row) -> Option<(usize, &Item<'_>)> {
        let index = row.index()?;
        Some((index, self.items.get(index)?))
    }

    fn picked(&self, index: usize) -> Option<(usize, String, String)> {
        let item = self.items.get(index)?;
        Some((index, item.id.to_owned(), item.label.to_owned()))
    }

    /// The rows that what `choosing` typed leaves: the items whose label,
    /// detail or, as [`finds_more`](Self::finds_more) says, more holds every
    /// word of it, ignoring case, those whose label does first; then, for
    /// free text, the typed answer. In a tree they keep the list's order:
    /// with nothing typed, the items whose branches are all open; else
    /// those found, the branches above them, and what an open branch found
    /// holds.
    pub(crate) fn rows(&self, choosing: &PickerInput) -> Vec<Row> {
        let lower = choosing.filter.to_lowercase();
        let all = lower.trim().is_empty();
        let finds = |item: &Item<'_>| self.finds(&lower, item);
        let mut rows: Vec<Row> = if self.tree() {
            let shown = self.shown(&choosing.open, (!all).then_some(&finds));
            (shown.into_iter().enumerate())
                .filter(|(_, shown)| *shown)
                .map(|(index, _)| Row::Item(index))
                .collect()
        } else if all {
            (0..self.items.len()).map(Row::Item).collect()
        } else {
            let found = (self.items.iter().enumerate()).filter(|(_, item)| finds(item));
            let (named, beside): (Vec<_>, Vec<_>) =
                found.partition(|(_, item)| holds(&lower, &[Some(item.label)]));
            (named.into_iter().chain(beside))
                .map(|(index, _)| Row::Item(index))
                .collect()
        };
        if self.free_text {
            rows.push(Row::Typed);
        }
        rows
    }

    /// Whether `lower`, typed in lower case, finds `item`: its label,
    /// detail or, as [`finds_more`](Self::finds_more) says, more holds
    /// every word.
    fn finds(&self, lower: &str, item: &Item<'_>) -> bool {
        let more = item.more.filter(|_| self.finds_more);
        holds(lower, &[Some(item.label), item.detail, more])
    }

    /// The row what `choosing` typed selects: in a tree, the
    /// first item whose label or, as [`finds_more`](Self::finds_more)
    /// says, more is what was typed; else the first item whose label holds
    /// it and no such item under it follows; else the first item found
    /// with no item found under it. So a search lands on what it names
    /// rather than on what only mentions it. Without a tree, the first.
    pub(crate) fn found_row(&self, choosing: &PickerInput) -> usize {
        if !self.tree() || choosing.filter.trim().is_empty() {
            return 0;
        }
        let lower = choosing.filter.trim().to_lowercase();
        let rows = self.rows(choosing);
        let item = |row: &Row| self.item(row);
        let is = |said: &str| said.to_lowercase() == lower;
        let named = |item: &Item<'_>| {
            is(item.label) || item.more.filter(|_| self.finds_more).is_some_and(is)
        };
        let labelled = |item: &Item<'_>| holds(&lower, &[Some(item.label)]);
        let found = |item: &Item<'_>| self.finds(&lower, item);
        // The first row `matches` takes that no row it takes under it follows.
        let deepest = |matches: &dyn Fn(&Item<'_>) -> bool| {
            rows.iter().position(|row| {
                item(row).is_some_and(|(index, shown)| {
                    matches(shown)
                        && !(rows.iter().filter_map(item)).any(|(other, below)| {
                            matches(below) && self.branches(other).any(|branch| branch == index)
                        })
                })
            })
        };
        (rows
            .iter()
            .position(|row| item(row).is_some_and(|(_, shown)| named(shown))))
        .or_else(|| deepest(&labelled))
        .or_else(|| deepest(&found))
        .unwrap_or(0)
    }

    /// Whether it has a tree: an item sits under another.
    pub(crate) fn tree(&self) -> bool {
        self.items.iter().any(|item| item.parent.is_some())
    }

    /// Which items a tree shows with the branches `open`: with nothing
    /// typed, those whose branches are all open; else those `finds` finds,
    /// the branches above them, and those under an open branch found
    /// through open branches.
    fn shown(&self, open: &[usize], finds: Option<&dyn Fn(&Item<'_>) -> bool>) -> Vec<bool> {
        // A parent always precedes its children. Propagate through open
        // branches before revealing ancestors so siblings stay hidden.
        let mut shown = Vec::with_capacity(self.items.len());
        for (index, item) in self.items.iter().enumerate() {
            let inherited = self.parent(index).map_or(finds.is_none(), |parent| {
                shown.get(parent) == Some(&true) && open.contains(&parent)
            });
            shown.push(inherited || finds.is_some_and(|finds| finds(item)));
        }
        if finds.is_none() {
            return shown;
        }
        for index in (0..self.items.len()).rev() {
            if shown.get(index) == Some(&true)
                && let Some(parent) = self.parent(index)
                && let Some(above) = shown.get_mut(parent)
            {
                *above = true;
            }
        }
        shown
    }

    /// The branch the item at `index` sits under, when it is listed before
    /// it.
    pub(crate) fn parent(&self, index: usize) -> Option<usize> {
        let parent = self.items.get(index)?.parent?;
        (parent < index).then_some(parent)
    }

    /// The branches above the item at `index`, nearest first.
    pub(crate) fn branches(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.parent(index), |branch| self.parent(*branch))
    }

    /// Whether the item at `index` is a branch: another sits under it.
    pub(crate) fn is_branch(&self, index: usize) -> bool {
        (0..self.items.len()).any(|other| self.parent(other) == Some(index))
    }

    /// How the item at `index` shows with `ticked`.
    pub(crate) fn tick(&self, index: usize, ticked: &[usize]) -> TickBox {
        let parents: Vec<_> = self.items.iter().map(|item| item.parent).collect();
        TickBox::of(&parents, index, ticked)
    }
}

/// A row of a shown choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Row {
    /// The item or choice at this position.
    Item(usize),
    /// What is typed, as the answer.
    Typed,
}

impl Row {
    fn index(&self) -> Option<usize> {
        match *self {
            Self::Item(index) => Some(index),
            Self::Typed => None,
        }
    }
}

/// A question shown for an attached agent. Unlike inserting [`Ask`], this
/// creates no local effect. The front forwards the resulting [`Pick`](rig_harness::pick::Pick) to
/// the owner of the question.
#[derive(Component)]
pub struct AttachedQuestion(pub Ask);

/// The pickers and open questions the view can show.
#[derive(SystemParam)]
pub(crate) struct Choices<'w, 's> {
    pickers: Query<'w, 's, &'static Picker>,
    asks: Query<'w, 's, &'static Ask, (Without<Outcome>, Without<Settled>, Without<SupersededBy>)>,
    attached: Query<'w, 's, &'static AttachedQuestion>,
    keys: Query<'w, 's, &'static ChoiceKeys>,
    agents: Query<'w, 's, &'static ForAgent>,
}

impl Choices<'_, '_> {
    /// Whether the open question `ask`, answered in the input, is one a
    /// line sent to `agent` waits for: a question about it that takes
    /// text, one first shown beside the work too.
    pub(crate) fn takes_line_of(&self, ask: Entity, agent: Option<Entity>) -> bool {
        let about = self.agents.get(ask).ok().map(|about| about.0);
        let takes = |ask: &Ask| ask.free_text;
        agent.is_some() && about == agent && self.asks.get(ask).is_ok_and(takes)
    }

    /// How `entity` is shown, while it is an open picker or question.
    pub(crate) fn shown(&self, entity: Entity) -> Option<Listing<'_>> {
        let keys = self.keys.get(entity).map_or(&[][..], |keys| &keys.0);
        if let Ok(picker) = self.pickers.get(entity) {
            return Some(Listing {
                title: &picker.title,
                body: &picker.body,
                items: picker
                    .items
                    .iter()
                    .map(|item| Item {
                        id: &item.command,
                        label: &item.label,
                        detail: item.detail.as_deref(),
                        checked: item.checked,
                        more: item.more.as_deref().or(item.detail.as_deref()),
                        parent: item.parent,
                    })
                    .collect(),
                free_text: picker.free_text,
                secret: picker.secret,
                ticks: picker.multiple,
                multiple: picker.multiple,
                selected: picker.selected,
                open_all: picker.open_all,
                edit: None,
                keys,
                finds_more: true,
            });
        }
        let ask = self
            .asks
            .get(entity)
            .ok()
            .or_else(|| self.attached.get(entity).ok().map(|a| &a.0))?;
        Some(listing(ask, keys))
    }
}

/// How `ask` is listed, with `keys` of its own.
fn listing<'a>(ask: &'a Ask, keys: &'a [(KeyCode, ChoiceAction)]) -> Listing<'a> {
    Listing {
        title: &ask.title,
        body: &ask.body,
        items: ask
            .choices
            .iter()
            .map(|choice| Item {
                id: &choice.id,
                label: &choice.label,
                detail: None,
                checked: choice.checked,
                more: choice.more.as_deref(),
                parent: None,
            })
            .collect(),
        free_text: ask.free_text,
        secret: false,
        // A choice may go with a note.
        ticks: ask.multiple || (ask.free_text && !ask.choices.is_empty()),
        multiple: ask.multiple,
        selected: 0,
        open_all: false,
        // One beside the work is answered in the input once the user
        // chooses to type the answer, which one of choices only never takes.
        edit: (ask.initial.as_deref())
            .or((ask.multiline || ask.inline).then_some(""))
            .filter(|_| ask.free_text),
        keys,
        finds_more: false,
    }
}

/// What the user did on the question `old` shows, carried over to its
/// successor `new` by choice id: ticks (a new choice ticked as it starts),
/// what was typed, the row selected and the draft.
fn carried(choosing: PickerInput, old: &Ask, new: &Ask) -> PickerInput {
    let id_at = |index: &usize| old.choices.get(*index).map(|choice| choice.id.as_str());
    let ticked: Vec<&str> = choosing.ticked.iter().filter_map(id_at).collect();
    let was = |id: &str| old.choices.iter().any(|choice| choice.id == id);
    let choices = new.choices.iter().enumerate();
    let ticked = choices.filter(|(_, choice)| match was(&choice.id) {
        true => ticked.contains(&choice.id.as_str()),
        false => new.multiple && choice.checked,
    });
    let (old_rows, new_rows) = (
        listing(old, &[]).rows(&choosing),
        listing(new, &[]).rows(&choosing),
    );
    let row = match old_rows.get(choosing.selected) {
        Some(Row::Item(index)) => id_at(index)
            .and_then(|id| new.choices.iter().position(|choice| choice.id == id))
            .map(Row::Item),
        other => other.copied(),
    };
    let selected = row.and_then(|row| new_rows.iter().position(|known| *known == row));
    let ticked: Vec<usize> = ticked.map(|(index, _)| index).collect();
    PickerInput {
        touched: choosing.touched || !ticked.is_empty(),
        ticked,
        selected: selected.unwrap_or_default(),
        ..choosing
    }
}

/// One change cursor for pickers opened during input and by the agent loop.
/// Separate systems would each refill a changed picker on their next run.
#[derive(bevy_ecs::schedule::ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct QueueChoices;

pub(crate) fn refresh_choices(world: &mut World) {
    world.run_schedule(QueueChoices);
}

/// Keeps the queue of pickers and questions in the order they came, and
/// the first one shown: a new one waits, one closed or answered elsewhere
/// leaves, a changed question's successor takes its place with what the
/// user did, and a picker filled again keeps it. A question shown beside
/// the work waits in its own list.
pub(crate) fn queue_choices(
    mut view: ResMut<TuiView>,
    mut editors: Query<(&mut Editor, Has<MainEditor>)>,
    (pickers, filled): (Query<Entity, Added<Picker>>, Query<(), Changed<Picker>>),
    asks: Query<(Entity, &Effect, &Ask), Added<Ask>>,
    attached: Query<(Entity, &AttachedQuestion), Added<AttachedQuestion>>,
    (superseded, every_ask): (Query<(&Ask, &SupersededBy)>, Query<&Ask>),
    mut showing: Query<(Entity, &mut PickerInput)>,
    choices: Choices,
    mut commands: Commands,
) {
    // A question taken away while in the input, never closed, takes its
    // answer with it and gives back the draft, as one refused does.
    for (mut editor, _) in &mut editors {
        let shown = |ask| showing.get(ask).is_ok_and(|(_, shown)| shown.in_input());
        if editor.answering().is_some_and(|ask| !shown(ask)) {
            editor.drop_question();
        }
    }
    let state = view.bypass_change_detection();
    // A changed question takes its place in the queue, and in front.
    let successor = |entity: &Entity| superseded.get(*entity).ok().map(|(_, by)| by.0);
    for slot in state.queue.iter_mut().chain(state.inline.iter_mut()) {
        *slot = successor(slot).unwrap_or(*slot);
    }
    if state.queue.len() > 1 {
        let mut seen = std::collections::HashSet::new();
        state.queue.retain(|entity| seen.insert(*entity));
    }
    // The one shown, and whether it is answered in the input.
    let mut before = None;
    for (entity, shown) in &showing {
        before = Some((entity, shown.in_input()));
        if let Ok((old, by)) = superseded.get(entity)
            && let Ok(new) = every_ask.get(by.0)
            && let Some(listed) = choices.shown(by.0)
        {
            let next = by.0;
            // A successor answered elsewhere than the one shown, in the
            // input or over the transcript, is shown from the start, below,
            // which gives the draft back or takes the input.
            if shown.in_input() != listed.edit.is_some() {
                continue;
            }
            take_down(entity, &mut commands);
            commands
                .entity(next)
                .try_insert(carried(shown.clone(), old, new));
            for (mut editor, _) in &mut editors {
                if editor.answering() == Some(entity) {
                    editor.answer_instead(next);
                }
            }
            before = Some((next, shown.in_input()));
        }
    }
    let inline_before = state.inline.clone();
    let mut asked: Vec<(Entity, &Effect, &Ask)> = asks.iter().collect();
    asked.sort_by_key(|(_, effect, _)| effect.id());
    let open = |entity: &Entity| {
        choices.pickers.contains(*entity)
            || choices.asks.contains(*entity)
            || choices.attached.contains(*entity)
    };
    state.queue.retain(open);
    state.inline.retain(open);
    let added = asked
        .into_iter()
        .map(|(entity, _, ask)| (entity, ask.inline))
        .chain(attached.iter().map(|(e, q)| (e, q.0.inline)));
    for (entity, inline) in pickers.iter().map(|entity| (entity, false)).chain(added) {
        let queue = if inline {
            &mut state.inline
        } else {
            &mut state.queue
        };
        if !queue.contains(&entity) && open(&entity) {
            queue.push(entity);
        }
    }
    if state.inline != inline_before {
        view.set_changed();
    }
    let front = view.queue.first().copied();
    if front == before.map(|(shown, _)| shown) {
        // A question in the input whose editor is gone, such as a closed
        // panel's, goes to the main one, which keeps its draft.
        if let Some((ask, true)) = before
            && !(editors.iter()).any(|(editor, _)| editor.answering() == Some(ask))
            && let Some(initial) = choices.shown(ask).and_then(|shown| shown.edit)
            && let Some((mut main, _)) = editors.iter_mut().find(|(_, main)| *main)
        {
            main.answer(ask, initial);
        }
        if let Some(front) = front.filter(|front| filled.contains(*front))
            && let Ok((_, mut state)) = showing.get_mut(front)
            && let Some(listing) = choices.shown(front)
        {
            refill(&mut state, &listing);
        }
        return;
    }
    // No editor keeps the answer to one taken down, a panel's neither.
    for (mut editor, _) in &mut editors {
        if editor.answering().is_some_and(|ask| showing.contains(ask)) {
            editor.drop_question();
        }
    }
    let mut main = editors
        .iter_mut()
        .find_map(|(editor, main)| main.then_some(editor));
    let mut none = Editor::default();
    let input = main.as_deref_mut().unwrap_or(&mut none);
    show_first(&view, &choices, (&showing, input), &mut commands);
}

/// Where the terminal view takes in this frame's pickers and questions, in
/// `Update` after the agent loop, and finds a picker's selection again
/// when it was filled again. A plugin that fills a picker again in `Update`
/// does so before it, so the next key acts on the rows shown.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChoiceSystems;

/// Selects again, in `shown` filled again, the item `state` had selected,
/// at its place with its command and label, else by its command, else by
/// its label, among the rows what is typed leaves; else the row it was on,
/// as far as there are rows. The ticked items and the open branches are
/// found again as [`moved`] finds them; one gone is dropped.
fn refill(state: &mut PickerInput, shown: &Listing<'_>) {
    let was = std::mem::replace(&mut state.listed, listed(shown));
    let moved = moved(&was, &state.listed);
    for marked in [&mut state.open, &mut state.ticked] {
        let now = |index: &usize| moved.get(*index).copied().flatten();
        *marked = marked.iter().filter_map(now).collect();
        marked.sort_unstable();
        marked.dedup();
    }
    let rows = shown.rows(state);
    let found = state.picked.as_ref().and_then(|(at, id, label)| {
        let find = |matches: &dyn Fn(usize, &Item<'_>) -> bool| {
            rows.iter()
                .position(|row| shown.item(row).is_some_and(|(i, item)| matches(i, item)))
        };
        find(&|i, item| i == *at && item.id == id && item.label == label)
            .or_else(|| find(&|_, item| !id.is_empty() && item.id == id))
            .or_else(|| find(&|_, item| item.label == label))
    });
    let selected = found.unwrap_or(state.selected);
    state.selected = selected.min(rows.len().saturating_sub(1));
}

/// Each item's id and label, as [`PickerInput::listed`] notes them.
fn listed(shown: &Listing<'_>) -> Vec<(String, String)> {
    let named = |item: &Item<'_>| (item.id.to_owned(), item.label.to_owned());
    shown.items.iter().map(named).collect()
}

/// Where each item of `was` is in `now`, both as ids and labels, each item
/// of `now` being at most one of `was`: among those with its id and label,
/// in their order; else, when it has an id, among those left with that id,
/// its label changed. A label never stands for an id.
fn moved(was: &[(String, String)], now: &[(String, String)]) -> Vec<Option<usize>> {
    let mut alike: HashMap<(&str, &str), VecDeque<usize>> = HashMap::new();
    for (index, (id, label)) in now.iter().enumerate() {
        let alike = alike.entry((id.as_str(), label.as_str()));
        alike.or_default().push_back(index);
    }
    let mut moved: Vec<_> = was
        .iter()
        .map(|(id, label)| alike.get_mut(&(id.as_str(), label.as_str()))?.pop_front())
        .collect();
    if moved.iter().all(Option::is_some) {
        return moved;
    }
    let mut left: Vec<usize> = alike.into_values().flatten().collect();
    left.sort_unstable();
    let mut renamed: HashMap<&str, VecDeque<usize>> = HashMap::new();
    for index in left {
        if let Some((id, _)) = now.get(index).filter(|(id, _)| !id.is_empty()) {
            renamed.entry(id.as_str()).or_default().push_back(index);
        }
    }
    for ((id, _), to) in was.iter().zip(&mut moved) {
        if to.is_none() {
            *to = renamed.get_mut(id.as_str()).and_then(VecDeque::pop_front);
        }
    }
    moved
}

/// Takes down the picker or question `shown`, closed.
pub(crate) fn take_down(shown: Entity, commands: &mut Commands) {
    commands
        .entity(shown)
        .try_remove::<(PickerInput, Highlighted, Ticked)>();
}

/// Shows the first of the queue still open, from the start, in place of
/// the one `showing`. A question answered in the input takes the input,
/// keeping the draft, which comes back when it closes.
pub(crate) fn show_first(
    view: &TuiView,
    choices: &Choices,
    (showing, input): (&Query<(Entity, &mut PickerInput)>, &mut Editor),
    commands: &mut Commands,
) {
    for (entity, shown) in showing {
        if shown.in_input() {
            input.drop_question();
        }
        take_down(entity, commands);
    }
    let first = view.queue.iter().find_map(|&entity| {
        let shown = choices.shown(entity)?;
        let in_input = shown.edit.is_some();
        if let Some(initial) = shown.edit {
            input.answer(entity, initial);
        }
        let items = shown.items.iter().enumerate();
        let ticked: Vec<usize> = items
            .filter(|(_, item)| shown.multiple && item.checked)
            .map(|(index, _)| index)
            .collect();
        let selected = shown.selected.min(shown.items.len().saturating_sub(1));
        // Noted at once, so a picker filled again before its first frame
        // finds the item it opened on, not the row at that index.
        let picked = if in_input {
            None
        } else {
            shown.picked(selected)
        };
        let mut state = PickerInput {
            selected,
            touched: !ticked.is_empty(),
            ticked,
            in_input,
            picked,
            // The branches above the item selected at first are open.
            open: if shown.open_all {
                (0..shown.items.len())
                    .filter(|&index| shown.is_branch(index))
                    .collect()
            } else {
                shown.branches(selected).collect()
            },
            listed: listed(&shown),
            ..Default::default()
        };
        let rows = shown.rows(&state);
        if let Some(row) = rows.iter().position(|row| *row == Row::Item(selected)) {
            state.selected = row;
        }
        Some((entity, state))
    });
    if let Some((entity, state)) = first {
        commands.entity(entity).try_insert(state);
    }
}

/// Keeps [`Highlighted`] on the picker or question shown over the
/// transcript at the item its selected row is, and none on a typed answer,
/// and [`Ticked`] at its ticks in one of several; and notes that item for a
/// picker filled again, unless it was filled since: its selection is found
/// again first.
pub(crate) fn mark_highlighted(
    mut showing: Query<(
        Entity,
        &mut PickerInput,
        Option<&Highlighted>,
        Option<&Ticked>,
    )>,
    filled: Query<(), Changed<Picker>>,
    choices: Choices,
    mut commands: Commands,
) {
    for (entity, mut state, highlighted, ticked) in &mut showing {
        let Some(shown) = choices.shown(entity).filter(|_| !state.in_input()) else {
            continue;
        };
        if shown.multiple && ticked.is_none_or(|ticked| ticked.0 != state.ticked) {
            commands
                .entity(entity)
                .try_insert(Ticked(state.ticked.clone()));
        }
        let index = shown.selection(&state);
        let picked = index.and_then(|index| shown.picked(index));
        if state.picked != picked && !filled.contains(entity) {
            state.bypass_change_detection().picked = picked;
        }
        match index {
            Some(index) if highlighted != Some(&Highlighted(index)) => {
                commands.entity(entity).try_insert(Highlighted(index));
            }
            None if highlighted.is_some() => {
                commands.entity(entity).try_remove::<Highlighted>();
            }
            _ => {}
        }
    }
}

/// Handles a key in the shown choice; returns what closes it: `Some(None)`
/// for closing without a choice.
pub(crate) fn choice_key(
    key: KeyEvent,
    choosing: &mut PickerInput,
    shown: &Listing<'_>,
) -> Option<Option<Chosen>> {
    let control = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);
    let rows = shown.rows(choosing);
    let last = rows.len().saturating_sub(1);
    let typing =
        !choosing.filter.is_empty() || matches!(rows.get(choosing.selected), Some(Row::Typed));
    let bound = shown.keys.iter().find(|(code, _)| {
        *code == key.code && !control && !alt && !(typing && matches!(code, KeyCode::Char(_)))
    });
    match bound.map(|(_, action)| *action) {
        Some(ChoiceAction::Tick) if shown.ticks => {
            tick(choosing, shown, &rows);
        }
        Some(ChoiceAction::TickAll) if shown.multiple => {
            choosing.ticked = rows.iter().filter_map(Row::index).collect();
            choosing.ticked.sort_unstable();
            choosing.touched = true;
        }
        Some(ChoiceAction::TickNone) if shown.ticks => {
            choosing.ticked.clear();
            choosing.touched = true;
        }
        Some(ChoiceAction::More) => choosing.more = !choosing.more,
        Some(ChoiceAction::Answer) => return answer(choosing, shown, &rows),
        Some(ChoiceAction::Close) => return Some(None),
        Some(_) => {}
        None => match key.code {
            KeyCode::Up if shift => choosing.scroll = choosing.scroll.saturating_sub(1),
            KeyCode::Down if shift => choosing.scroll = choosing.scroll.saturating_add(1),
            KeyCode::Esc => return Some(None),
            KeyCode::Char('c') if control => return Some(None),
            KeyCode::Char(_) if control || alt => {}
            KeyCode::Char(_) | KeyCode::Backspace => {
                if let KeyCode::Char(c) = key.code {
                    choosing.filter.push(c);
                } else {
                    choosing.filter.pop();
                }
                choosing.selected = shown.found_row(choosing);
            }
            KeyCode::Up => choosing.selected = choosing.selected.saturating_sub(1),
            KeyCode::Down => choosing.selected = (choosing.selected + 1).min(last),
            KeyCode::PageUp => choosing.selected = choosing.selected.saturating_sub(PAGE),
            KeyCode::PageDown => choosing.selected = (choosing.selected + PAGE).min(last),
            KeyCode::Right if shown.tree() => unfold(choosing, shown, &rows, true),
            KeyCode::Left if shown.tree() => unfold(choosing, shown, &rows, false),
            KeyCode::Right => choosing.more = true,
            KeyCode::Left => choosing.more = false,
            KeyCode::Tab if shown.ticks => {
                if tick(choosing, shown, &rows) {
                    choosing.selected = (choosing.selected + 1).min(last);
                }
            }
            KeyCode::Enter => return answer(choosing, shown, &rows),
            _ => {}
        },
    }
    None
}

/// In a tree, opens the selected branch or goes to its first item
/// (`open`), else closes it or goes up to the selected item's branch.
fn unfold(choosing: &mut PickerInput, shown: &Listing<'_>, rows: &[Row], open: bool) {
    let Some(&Row::Item(index)) = rows.get(choosing.selected) else {
        return;
    };
    match (open, shown.is_branch(index), choosing.open.contains(&index)) {
        (true, true, false) => choosing.open.push(index),
        (true, true, true) => choosing.selected = (choosing.selected + 1).min(rows.len() - 1),
        (false, true, true) => choosing.open.retain(|branch| *branch != index),
        (false, _, _) => {
            if let Some(parent) = shown.parent(index)
                && let Some(at) = rows.iter().position(|row| *row == Row::Item(parent))
            {
                choosing.selected = at;
            }
        }
        (true, false, _) => {}
    }
}

/// Ticks or unticks the selected item, switching a branch over its items
/// as [`PickerInput`] says; whether one is selected.
fn tick(choosing: &mut PickerInput, shown: &Listing<'_>, rows: &[Row]) -> bool {
    let Some(Row::Item(index)) = rows.get(choosing.selected) else {
        return false;
    };
    if shown.multiple && shown.is_branch(*index) {
        let on = choosing.ticked.contains(index);
        match shown.tick(*index, &choosing.ticked) {
            TickBox::On | TickBox::Mixed => choosing.ticked.retain(|ticked| ticked != index),
            TickBox::Off if !on => choosing.ticked.push(*index),
            TickBox::Off => {
                let under = (0..shown.items.len())
                    .filter(|item| shown.branches(*item).any(|branch| branch == *index));
                choosing.ticked.extend(under);
            }
        }
        choosing.ticked.sort_unstable();
        choosing.ticked.dedup();
    } else {
        match choosing.ticked.binary_search(index) {
            Ok(at) => {
                choosing.ticked.remove(at);
            }
            Err(_) if !shown.multiple => choosing.ticked = vec![*index],
            Err(at) => choosing.ticked.insert(at, *index),
        }
    }
    choosing.touched = true;
    true
}

/// What Enter answers: the selected row, or once ticks are in play in a
/// choice of several, exactly the ticked items; the typed answer with the
/// ticked items as its note's.
fn answer(choosing: &PickerInput, shown: &Listing<'_>, rows: &[Row]) -> Option<Option<Chosen>> {
    match rows.get(choosing.selected)? {
        Row::Item(_) if choosing.touched && shown.multiple => {
            Some(Some(Chosen::items(choosing.ticked.clone())))
        }
        Row::Item(index) => Some(Some(Chosen::item(*index))),
        Row::Typed if choosing.filter.trim().is_empty() => None,
        Row::Typed => {
            let chosen = Chosen::items(choosing.ticked.clone());
            Some(Some(chosen.with_text(choosing.filter.trim())))
        }
    }
}

/// Whether `said`, joined and in lower case, holds every word of `lower`.
fn holds(lower: &str, said: &[Option<&str>]) -> bool {
    let joined: String = said.iter().flatten().flat_map(|s| [s, "\n"]).collect();
    let joined = joined.to_lowercase();
    lower.split_whitespace().all(|word| joined.contains(word))
}

/// Marks the transcript pane that draws a picker's conversation preview.
#[derive(Component)]
pub(crate) struct PreviewPane;

/// Keeps a transcript pane over the conversation a picker shown previews
/// ([`PickPreview::Conversation`]) in the right half of the picker, above
/// its keys, scrolled to its entry, and none once the picker is closed or
/// previews something else.
pub(crate) fn follow_previews(
    showing: Query<(Entity, &PickerInput, Ref<PickPreview>)>,
    panes: Query<(Entity, &ChildOf), With<PreviewPane>>,
    mut commands: Commands,
) {
    let previewing = |picker: Entity| {
        let shown = showing.get(picker).ok();
        let shown = shown.filter(|(_, state, _)| !state.in_input());
        shown.filter(|(.., preview)| matches!(**preview, PickPreview::Conversation { .. }))
    };
    for (pane, of) in &panes {
        if previewing(of.parent()).is_none() {
            commands.entity(pane).despawn();
        }
    }
    for (picker, _, preview) in &showing {
        let PickPreview::Conversation { conversation, at } = &*preview else {
            continue;
        };
        let pane = panes.iter().find(|(_, of)| of.parent() == picker);
        if previewing(picker).is_none() || pane.is_some() && !preview.is_changed() {
            continue;
        }
        let source = TranscriptSource::Value(window(conversation, *at));
        let shown = TranscriptPane::new(source).titled("preview");
        let pane = match pane {
            Some((pane, _)) => commands.entity(pane).insert(shown).id(),
            None => {
                let within = Placement::Within {
                    panel: picker,
                    part: 1,
                    of: 2,
                };
                let spawned = (shown, TuiPanel::new(within), PreviewPane, ChildOf(picker));
                commands.spawn(spawned).id()
            }
        };
        let item = at.map(TranscriptItem::Message);
        commands.trigger(ScrollTo {
            pane,
            item,
            row: ItemRow::Top(0),
        });
    }
}

/// The part of `conversation` a preview lays out, its entries keeping
/// their ids: `at`'s entry, else the last, then the entries after it, then
/// those before it, until they pass [`PREVIEW_BYTES`]. Its edges may take in
/// more, so no call is parted from its results, and no stopped call from
/// the entry its stop is drawn under. Turn records stay; other asides stay
/// when drawn within it.
fn window(
    conversation: &conversation::Conversation,
    at: Option<MessageId>,
) -> conversation::Conversation {
    let messages = conversation.messages();
    let at = at.and_then(|at| conversation.index_of(at));
    let first = at.unwrap_or(messages.len().saturating_sub(1));
    let mut size = messages.get(first).map_or(0, |message| drawn_size(message));
    let mut within = |message: &Message| {
        let fits = size < PREVIEW_BYTES;
        if fits {
            size += drawn_size(message);
        }
        fits
    };
    let after = messages.iter().skip(first.saturating_add(1));
    let after = after.take_while(|message| within(message)).count();
    let before = messages.iter().take(first).rev();
    let before = before.take_while(|message| within(message)).count();
    let mut start = first - before;
    let mut end = (first + 1 + after).min(messages.len());
    while start > 0 && safe_start(messages, start) != start {
        start -= 1;
    }
    end = safe_start(messages, end);
    // A stop past the end takes the window to it when the reply whose
    // calls it answered, the last of its turn asking for one, is in it.
    let stopped = |turn: TurnRecord, end: usize| {
        let Some(TurnEnd::Stopped {
            at: Some(stop),
            calls,
            ..
        }) = turn.end
        else {
            return None;
        };
        let stop = conversation.index_of(stop).filter(|stop| *stop >= end)?;
        let asked = calls
            .iter()
            .filter_map(|call| conversation.index_of(call.reply));
        (start..end).contains(&asked.max()?).then_some(stop)
    };
    while let Some(stop) = conversation
        .turns()
        .find_map(|(_, turn)| stopped(turn, end))
    {
        end = safe_start(messages, stop.saturating_add(1));
    }
    let mut shown = conversation.view();
    shown.splice(end.., [], Author::rig());
    shown.splice(..start, [], Author::rig());
    for (id, aside) in conversation.asides() {
        if aside.kind == TURN {
            continue;
        }
        match TranscriptSlot::of_aside(aside, conversation, None) {
            TranscriptSlot::Top if start == 0 => {}
            TranscriptSlot::After(index) if index.saturating_add(1) == start => {
                let top = Aside {
                    after: None,
                    ..aside.clone()
                };
                shown.replace_aside(id, top);
            }
            TranscriptSlot::After(index) | TranscriptSlot::Inside(index, _)
                if (start..end).contains(&index) => {}
            _ => {
                shown.remove_aside(id);
            }
        }
    }
    shown
}

/// About how much of `message` is drawn, in bytes: its text, reasoning,
/// calls' arguments and text or JSON results. Media, a provider's own
/// data and system messages draw a row or nothing.
fn drawn_size(message: &Message) -> usize {
    match message {
        Message::System { .. } => 0,
        Message::User { content } => content
            .iter()
            .map(|item| match item {
                UserContent::Text(text) => text.text.len(),
                UserContent::ToolResult(result) => result
                    .content
                    .iter()
                    .map(|part| match part {
                        ToolResultContent::Text(text) => text.text.len(),
                        ToolResultContent::Json { value } => json_len(value),
                        _ => 0,
                    })
                    .sum(),
                _ => 0,
            })
            .sum(),
        Message::Assistant(reply) => reply
            .content
            .iter()
            .map(|item| match item {
                AssistantContent::Text(text) => text.text.len(),
                AssistantContent::Reasoning(reasoning) => reasoning.text.len(),
                AssistantContent::ToolCall(call) => json_len(&call.function.arguments),
                _ => 0,
            })
            .sum(),
    }
}

/// The strip that shows the question asked beside the work, if any
/// ([`Ask::inline`]), with the keys that answer it: one row while one
/// shows, none otherwise, in a panel at the top or the bottom. The default
/// screen's is above the input.
#[derive(Component, Clone, Copy, Debug, Default)]
#[require(TuiPanel = TuiPanel::new(Placement::Bottom(Constraint::Length(1))))]
pub struct InlineStrip;

/// Draws the question shown beside the work in each strip with room.
pub(crate) fn draw_inline_strips(
    mut strips: Query<&mut PanelCanvas, With<InlineStrip>>,
    view: Res<TuiView>,
    choices: Choices,
) {
    let Some(ask) = view.inline.first().and_then(|&ask| choices.shown(ask)) else {
        return;
    };
    for mut canvas in &mut strips {
        canvas.render(inline_line(&ask));
    }
}

/// The strip of a question shown beside the work: its title and the keys
/// that answer it.
fn inline_line(ask: &Listing<'_>) -> Line<'static> {
    let mut spans = vec![
        Span::from("? ").yellow().bold(),
        Span::from(ask.title.to_owned()).bold(),
        Span::from(" "),
    ];
    let typed = ask.free_text.then_some("Answer…");
    let labels = ask.items.iter().map(|item| item.label).chain(typed);
    for (index, label) in labels.take(9).enumerate() {
        spans.push(Span::from(format!(" [Alt+{} {label}]", index + 1)).cyan());
    }
    spans.push(Span::from(" [Alt+0 Dismiss]").dim());
    Line::from(spans)
}

#[cfg(test)]
mod tests;
