use super::*;
use crate::fox::Mood;
use crate::screen::Picture;
use crate::tests::keep;

fn look(mood: Mood, beside: Beside) -> Look {
    Look {
        mood,
        hears: true,
        number: None,
        beside,
    }
}

/// The picture on something dark, for a person to look at.
fn painted(name: &str, painter: &mut Painter, look: &Look, typed: &str) -> Vec<u8> {
    let pixels = painter.paint(look, typed, typed.len());
    let over = pixels.as_chunks::<4>().0.iter().flat_map(|pixel| {
        let [blue, green, red, alpha] = *pixel;
        [blue, green, red, 255].map(|part: u8| part.saturating_add((255 - alpha) / 5))
    });
    keep(
        name,
        &Picture::new(over.collect(), [ACROSS as u32, DOWN as u32]),
    );
    pixels
}

/// How many pixels there are of anything, left of her and right of `from`.
fn solid(pixels: &[u8], from: usize) -> usize {
    let rows = pixels.as_chunks::<4>().0.chunks(ACROSS);
    let beside = rows.flat_map(|row| row.iter().take(ACROSS - SIDE).skip(from));
    beside.filter(|pixel| pixel[3] > 0).count()
}

#[test]
fn a_line_is_cut_to_fit() {
    let width = |text: &str| text.chars().count() as f32;
    assert_eq!(cut("all of it", 9.0, width), "all of it");
    assert_eq!(cut("too much of it", 9.0, width), "too much…");
    assert_eq!(cut("été à Zürich", 5.0, width), "été…");
    assert_eq!(cut("no room", 0.5, width), "");
}

#[test]
fn she_is_drawn_with_and_without_a_line() {
    let mut painter = Painter::new();
    let resting = look(Mood::Resting, Beside::Nothing);
    let alone = painted("fox-resting.png", &mut painter, &resting, "");
    assert_eq!(alone.len(), ACROSS * DOWN * 4);
    assert_eq!(solid(&alone, 0), 0, "nothing beside her");

    let line = look(Mood::Resting, Beside::Line);
    let empty = painted("fox-line.png", &mut painter, &line, "");
    assert!(solid(&empty, 0) > 40_000);
    let accents = "Désabonne-moi de ça, Zoë — 平均 🦊";
    let typed = painted("fox-typed.png", &mut painter, &line, accents);
    assert_ne!(empty, typed);
    let long = "one word after another, ".repeat(200);
    let end = painted("fox-long.png", &mut painter, &line, &long);
    let other = painter.paint(&line, &format!("{long}!"), long.len() + 1);
    assert_ne!(end, other, "what is typed now is in sight");
    let first = painter.paint(&line, &long, 0);
    assert_ne!(end, first, "and so is the caret at the start");

    let said = |text: &str| look(Mood::Resting, Beside::Said(text.to_owned()));
    let short = painted("fox-said.png", &mut painter, &said("Done, Zoë."), "");
    assert_eq!(solid(&short, 0), solid(&short, 500), "as wide as it needs");
    let much = said("You are unsubscribed from the newsletter, and from the other two.");
    let much = painted("fox-said-much.png", &mut painter, &much, "");
    assert!(solid(&much, 0) > 40_000);

    let mut working = look(Mood::Acting, Beside::Nothing);
    let hers = painter.paint(&working, "", 0);
    working.number = Some(12);
    assert_ne!(painted("fox-of-12.png", &mut painter, &working, ""), hers);
    // Screens want no colour stronger than its alpha.
    for pixels in [&typed, &end, &much] {
        let mut pixels = pixels.as_chunks::<4>().0.iter();
        assert!(pixels.all(|[blue, green, red, alpha]| blue.max(green).max(red) <= alpha));
    }
}
