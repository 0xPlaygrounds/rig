use super::*;

#[test]
fn marks_registers_and_exclusions_resolve_verbatim_spans() {
    let mut ring = UtteranceRing::default();

    let u1 = ring
        .seal(
            "Changing the scale factor leaves stale textures in the cache.",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            None,
            100,
        )
        .unwrap();
    let mark = ring.set_mark(Some("cache_idea".to_owned()), 150);
    let u2 = ring
        .seal(
            "We should invalidate the atlas when DPI changes.",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            None,
            200,
        )
        .unwrap();
    let u3 = ring
        .seal(
            "Also add a regression test for 2x scale.",
            VoiceProviderKind::GeminiLive,
            UtteranceCloseReason::ProviderFinal,
            None,
            300,
        )
        .unwrap();
    // Simulated retrieval request utterance that must be excluded.
    let _u4 = ring
        .seal(
            "Put everything I said since the mark except this sentence into a draft.",
            VoiceProviderKind::GrokVoice,
            UtteranceCloseReason::Quiet,
            None,
            400,
        )
        .unwrap();

    let span = ring
        .resolve(&UtteranceSpanQuery::SinceMark {
            mark_id: Some(mark.id),
            mark_name: None,
            exclude_latest: 1,
        })
        .unwrap();
    assert_eq!(span.ids, vec![u2.id, u3.id]);
    assert_eq!(
        span.combined_verbatim_text,
        "We should invalidate the atlas when DPI changes. Also add a regression test for 2x scale."
    );

    let reg = ring
        .save_register(
            "cache_plan",
            &UtteranceSpanQuery::Ids {
                ids: vec![u1.id, u2.id],
            },
            450,
        )
        .unwrap();
    assert_eq!(reg.ids, vec![u1.id, u2.id]);
    let from_reg = ring
        .resolve(&UtteranceSpanQuery::Register {
            name: "cache_plan".to_owned(),
        })
        .unwrap();
    assert_eq!(from_reg.ids, vec![u1.id, u2.id]);
}

#[test]
fn evicted_utterances_and_expired_marks_never_fabricate_text() {
    let mut ring = UtteranceRing::new(UtteranceRingLimits {
        max_utterances: 2,
        max_total_chars: 1_000,
        max_marks: 4,
        max_registers: 4,
    });

    let mark = ring.set_mark(Some("start".to_owned()), 10);
    let u1 = ring
        .seal(
            "first",
            VoiceProviderKind::OpenAiRealtime,
            UtteranceCloseReason::Quiet,
            None,
            20,
        )
        .unwrap();
    let _u2 = ring
        .seal(
            "second",
            VoiceProviderKind::OpenAiRealtime,
            UtteranceCloseReason::Quiet,
            None,
            30,
        )
        .unwrap();
    let u3 = ring
        .seal(
            "third",
            VoiceProviderKind::OpenAiRealtime,
            UtteranceCloseReason::Quiet,
            None,
            40,
        )
        .unwrap();

    assert_eq!(ring.len(), 2);
    assert_eq!(
        ring.get(u1.id),
        Err(UtteranceLookupError::Expired { id: u1.id })
    );
    assert_eq!(
        ring.get(UtteranceId(99)),
        Err(UtteranceLookupError::NotFound {
            id: UtteranceId(99)
        })
    );
    assert_eq!(
        ring.resolve(&UtteranceSpanQuery::SinceMark {
            mark_id: Some(mark.id),
            mark_name: None,
            exclude_latest: 0,
        }),
        Err(UtteranceLookupError::MarkExpired {
            label: "start".to_owned()
        })
    );
    assert_eq!(ring.get(u3.id).unwrap().text, "third");
}

#[test]
fn ambiguous_mark_names_require_clarification() {
    let mut ring = UtteranceRing::default();
    let _m1 = ring.set_mark(Some("bug".to_owned()), 10);
    let _ = ring.seal(
        "alpha",
        VoiceProviderKind::GptLive,
        UtteranceCloseReason::Quiet,
        None,
        20,
    );
    let _m2 = ring.set_mark(Some("bug".to_owned()), 30);
    let _ = ring.seal(
        "beta",
        VoiceProviderKind::GptLive,
        UtteranceCloseReason::Quiet,
        None,
        40,
    );

    let err = ring
        .resolve(&UtteranceSpanQuery::SinceMark {
            mark_id: None,
            mark_name: Some("bug".to_owned()),
            exclude_latest: 0,
        })
        .unwrap_err();
    assert_eq!(
        err,
        UtteranceLookupError::Ambiguous {
            reference: "bug".to_owned(),
            candidates: 2,
        }
    );
}

#[test]
fn assembler_handles_missing_finals_and_rejects_late_fragments() {
    let cfg = Utterances {
        admission: CaptionAdmission::Heard {
            after_end: Duration::from_millis(500),
        },
        quiet: Duration::from_millis(300),
        deadline_after_end: Duration::from_millis(1_000),
        close_on_next_speech: true,
        close_on_substantive_reply: true,
    };
    let mut asm = UtteranceAssembler::new(cfg);

    // Start speaking at t=0, partial fragments arrive, provider never sends done=true.
    assert!(
        asm.on_activity(
            Duration::ZERO,
            TrackAt(Duration::ZERO),
            Activity::Started,
            None
        )
        .is_empty()
    );
    let (admitted1, closed1) = asm.on_caption(
        Duration::from_millis(100),
        TrackAt(Duration::from_millis(100)),
        "stale textures",
        false,
        None,
    );
    assert!(admitted1);
    assert!(closed1.is_empty());

    // Speech ends at t=400ms.
    assert!(
        asm.on_activity(
            Duration::from_millis(400),
            TrackAt(Duration::from_millis(400)),
            Activity::EndedAt(TrackAt(Duration::from_millis(400))),
            None
        )
        .is_empty()
    );

    // Within grace window (500ms after end): admitted.
    let (admitted2, _) = asm.on_caption(
        Duration::from_millis(600),
        TrackAt(Duration::from_millis(600)),
        "in the cache",
        false,
        None,
    );
    assert!(admitted2);

    // Quiet period elapses (600 + 300 = 900ms): seals without a `done: true` final!
    let sealed = asm
        .on_tick(Duration::from_millis(900))
        .expect("missing-final utterance must seal on quiet deadline");
    assert_eq!(sealed.0, "stale textures in the cache");
    assert_eq!(sealed.1, UtteranceCloseReason::Quiet);

    // Late fragment outside grace window (400 + 500 = 900ms < 1200ms): rejected!
    let (admitted_late, closed_late) = asm.on_caption(
        Duration::from_millis(1_200),
        TrackAt(Duration::from_millis(1_200)),
        "spurious echo",
        false,
        None,
    );
    assert!(!admitted_late);
    assert!(closed_late.is_empty());
}

#[test]
fn remote_material_purge_clears_ephemeral_utterances() {
    let mut ring = UtteranceRing::default();
    let local_ctx = OnsetContext {
        host: Some("local".to_owned()),
        ephemeral: false,
        ..OnsetContext::default()
    };
    let vm_ctx = OnsetContext {
        host: Some("vm-box2".to_owned()),
        ephemeral: true,
        ..OnsetContext::default()
    };
    let u_local = ring
        .seal(
            "local thought",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            Some(local_ctx),
            10,
        )
        .unwrap();
    let u_vm = ring
        .seal(
            "vm secret prompt",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            Some(vm_ctx),
            20,
        )
        .unwrap();

    assert_eq!(ring.purge_remote_material(), 1);
    assert_eq!(ring.get(u_local.id).unwrap().text, "local thought");
    assert_eq!(
        ring.get(u_vm.id),
        Err(UtteranceLookupError::Expired { id: u_vm.id })
    );
}
