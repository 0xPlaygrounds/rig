use super::*;

/// What a player holds covers for sound that is late by less, and no more.
#[test]
fn a_sound_is_a_gap_by_as_much_as_the_player_ran_dry() {
    let ms = Duration::from_millis;
    let gaps = |came: &[u64]| {
        let mut person = Person::new();
        for at in came {
            person.hears_at(ms(*at), FRAME);
        }
        person.heard.gaps
    };
    assert_eq!(gaps(&[0, 100, 200, 300]), [ms(0); 3]);
    assert_eq!(gaps(&[0, 190, 200, 300]), [ms(0); 3]);
    assert_eq!(gaps(&[0, 250, 260, 270]), [ms(50), ms(0), ms(0)]);
    // One that is late moves what follows, which is then in time again.
    assert_eq!(gaps(&[0, 250, 350, 550]), [ms(50), ms(0), ms(100)]);
}
