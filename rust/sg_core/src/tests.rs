use crate::hand::{recognize_hand, RuleFlags};
use crate::rng::{FastRng, LcgRandom};
use crate::scoring::{evaluate_play_analytical, execute_play_scoring, ZoneStats};
use crate::solver::{
    canonical_joker_order, generate_pareto_play_candidates, solve_optimal_joker_order_for_play,
};
use crate::state::GameState;
use crate::tables::{hand_base_values, informant_def, tier_def, wax_seal_def, SHOP_WAX_SEAL_IDS};
use crate::types::{
    Action, Card, Character, Edition, HandType, Informant, Insignia, Phase, ShopItem, Suit, Tier,
};

fn mk_card(id: u16, suit: Suit, rank: u8) -> Card {
    Card::new(id, suit, rank)
}

fn mk_card_ext(id: u16, suit: Suit, rank: u8, insignia: Insignia, edition: Edition) -> Card {
    let mut c = Card::new(id, suit, rank);
    c.insignia = insignia;
    c.edition = edition;
    c
}

#[test]
fn test_all_9_hands_and_inclusion_matrix() {
    let rules = RuleFlags::default();

    // 1. Straight Flush (A-K-Q-J-10 Rose)
    let sf = [
        mk_card(1, Suit::Rose, 1),
        mk_card(2, Suit::Rose, 13),
        mk_card(3, Suit::Rose, 12),
        mk_card(4, Suit::Rose, 11),
        mk_card(5, Suit::Rose, 10),
    ];
    let r = recognize_hand(&sf, rules);
    assert_eq!(r.primary_hand, HandType::StraightFlush);
    assert!(HandType::mask_contains(r.contained_mask, HandType::Flush));
    assert!(HandType::mask_contains(r.contained_mask, HandType::Straight));

    // 2. Four of a Kind: MUST NOT contain TwoPair!
    let fk = [
        mk_card(1, Suit::Rose, 7),
        mk_card(2, Suit::Feather, 7),
        mk_card(3, Suit::Snowflake, 7),
        mk_card(4, Suit::Moon, 7),
        mk_card(5, Suit::Rose, 2),
    ];
    let r = recognize_hand(&fk, rules);
    assert_eq!(r.primary_hand, HandType::FourOfAKind);
    assert_eq!(r.scoring_count, 4);
    assert!(HandType::mask_contains(r.contained_mask, HandType::ThreeOfAKind));
    assert!(HandType::mask_contains(r.contained_mask, HandType::OnePair));
    assert!(!HandType::mask_contains(r.contained_mask, HandType::TwoPair));

    // 3. Full House: MUST contain TwoPair!
    let fh = [
        mk_card(1, Suit::Rose, 8),
        mk_card(2, Suit::Feather, 8),
        mk_card(3, Suit::Snowflake, 8),
        mk_card(4, Suit::Moon, 3),
        mk_card(5, Suit::Rose, 3),
    ];
    let r = recognize_hand(&fh, rules);
    assert_eq!(r.primary_hand, HandType::FullHouse);
    assert!(HandType::mask_contains(r.contained_mask, HandType::TwoPair));
    assert!(HandType::mask_contains(r.contained_mask, HandType::ThreeOfAKind));
    assert!(HandType::mask_contains(r.contained_mask, HandType::OnePair));

    // 4. Flush
    let fl = [
        mk_card(1, Suit::Moon, 2),
        mk_card(2, Suit::Moon, 5),
        mk_card(3, Suit::Moon, 8),
        mk_card(4, Suit::Moon, 11),
        mk_card(5, Suit::Moon, 13),
    ];
    assert_eq!(recognize_hand(&fl, rules).primary_hand, HandType::Flush);

    // 5. Straight (A-2-3-4-5 low)
    let st_low = [
        mk_card(1, Suit::Rose, 1),
        mk_card(2, Suit::Feather, 2),
        mk_card(3, Suit::Snowflake, 3),
        mk_card(4, Suit::Moon, 4),
        mk_card(5, Suit::Rose, 5),
    ];
    assert_eq!(recognize_hand(&st_low, rules).primary_hand, HandType::Straight);

    // 6. Three of a Kind
    let tk = [
        mk_card(1, Suit::Rose, 9),
        mk_card(2, Suit::Feather, 9),
        mk_card(3, Suit::Snowflake, 9),
        mk_card(4, Suit::Moon, 4),
    ];
    let r = recognize_hand(&tk, rules);
    assert_eq!(r.primary_hand, HandType::ThreeOfAKind);
    assert_eq!(r.scoring_count, 3);

    // 7. Two Pair
    let tp = [
        mk_card(1, Suit::Rose, 5),
        mk_card(2, Suit::Feather, 5),
        mk_card(3, Suit::Snowflake, 9),
        mk_card(4, Suit::Moon, 9),
    ];
    assert_eq!(recognize_hand(&tp, rules).primary_hand, HandType::TwoPair);

    // 8. One Pair
    let op = [mk_card(1, Suit::Rose, 1), mk_card(2, Suit::Moon, 1)];
    assert_eq!(recognize_hand(&op, rules).primary_hand, HandType::OnePair);

    // 9. High Card (Ace beats King)
    let hc = [mk_card(1, Suit::Rose, 13), mk_card(2, Suit::Moon, 1)];
    let r = recognize_hand(&hc, rules);
    assert_eq!(r.primary_hand, HandType::HighCard);
    assert_eq!(r.scoring_mask, 0b10); // Ace at index 1
}

#[test]
fn test_external_rule_informants_and_chaos() {
    // Alliance (#20): Rose + Moon = Group 1; Snowflake + Feather = Group 2
    let alliance = RuleFlags {
        alliance: true,
        ..Default::default()
    };
    let rose_moon = [
        mk_card(1, Suit::Rose, 2),
        mk_card(2, Suit::Moon, 4),
        mk_card(3, Suit::Rose, 6),
        mk_card(4, Suit::Moon, 9),
        mk_card(5, Suit::Rose, 13),
    ];
    assert_eq!(recognize_hand(&rose_moon, alliance).primary_hand, HandType::Flush);

    // Clemency (#18) + Leap of Faith (#29): 4-card gap-2 Straight Flush!
    let clem_leap = RuleFlags {
        clemency: true,
        leap_of_faith: true,
        ..Default::default()
    };
    let hand = [
        mk_card(1, Suit::Feather, 2),
        mk_card(2, Suit::Feather, 4),
        mk_card(3, Suit::Feather, 5),
        mk_card(4, Suit::Feather, 7),
        mk_card(5, Suit::Rose, 13),
    ];
    let r = recognize_hand(&hand, clem_leap);
    assert_eq!(r.primary_hand, HandType::StraightFlush);
    assert_eq!(r.scoring_count, 4);

    // Radiatio (#15): all played cards score
    let rad = RuleFlags {
        radiatio: true,
        ..Default::default()
    };
    let pair_plus = [
        mk_card(1, Suit::Rose, 4),
        mk_card(2, Suit::Moon, 4),
        mk_card(3, Suit::Feather, 9),
    ];
    assert_eq!(recognize_hand(&pair_plus, rad).scoring_count, 3);

    // Chaos card always scores (+50 chips), skips retriggers & per-card joker hooks, keeps own Edition!
    let mut played = [
        mk_card(1, Suit::Rose, 10),
        mk_card_ext(2, Suit::Rose, 13, Insignia::Chaos, Edition::Cunning),
    ];
    let mut jokers = vec![
        Informant::new(2, Edition::None, false),  // Bloodrose Crown (+3 mult on Rose)
        Informant::new(34, Edition::None, false), // Encore (retrigger face)
        Informant::new(35, Edition::None, false), // Coronation (x2 on K/Q)
    ];
    let mut levels = [1u16; 9];
    let mut discards = 3;
    let mut money = 10;
    let mut rng = LcgRandom::new(42);
    let zs = ZoneStats::compute([&played, &[], &[], &[]]);
    let out = execute_play_scoring(
        &mut played,
        &[],
        &mut jokers,
        &mut levels,
        4,
        &mut discards,
        &mut money,
        zs,
        &mut rng,
    );
    // High Card (10): base 10 chips, 1 mult.
    // Card 0 (10 Rose): +10 chips, +3 mult (Bloodrose) -> chips=20, mult=4.
    // Card 1 (Chaos K Rose w/ Cunning): +50 chips (flat), +10 mult (Cunning edition), NO retrigger, NO Bloodrose, NO Coronation!
    // Total = (10 + 10 + 50) * (1 + 3 + 10) = 70 * 14 = 980.
    assert_eq!(out.primary_hand, HandType::HighCard);
    assert_eq!(out.scoring_count, 2);
    assert_eq!(out.score, 980);
}

#[test]
fn test_all_6_characters_and_8_tiers() {
    for &ch in &Character::ALL {
        let st = GameState::new(ch, Tier::T8, 12345);
        match ch {
            Character::RedRose => {
                assert_eq!(st.money, 14);
                assert_eq!(st.deck_cards.len() + st.hand_cards.len(), 52);
                assert_eq!(st.max_joker_slots(), 5);
            }
            Character::Alf => {
                assert_eq!(st.money, 4);
                assert_eq!(st.max_joker_slots(), 6);
                assert_eq!(st.hands_remaining, 3);
            }
            Character::Lorin => {
                assert_eq!(st.deck_cards.len() + st.hand_cards.len(), 40);
                assert!(st.deck_cards.iter().chain(&st.hand_cards).all(|c| c.rank <= 10));
            }
            Character::Bentham => {
                assert_eq!(st.money, 4);
                assert_eq!(st.hands_remaining, 4);
            }
            Character::Argos => {
                assert_eq!(st.hand_limit(), 10);
                assert_eq!(st.hand_cards.len(), 10);
                assert_eq!(st.max_joker_slots(), 4);
            }
            Character::Gratia => {
                assert_eq!(st.deck_cards.len() + st.hand_cards.len(), 52);
                assert!(st
                    .deck_cards
                    .iter()
                    .chain(&st.hand_cards)
                    .all(|c| matches!(c.suit, Suit::Moon | Suit::Feather)));
            }
        }
        // Tier VIII BlueNotes: 3 discards
        assert_eq!(st.discards_remaining, 3);
    }

    // Verify all 8 tiers match rules.txt
    assert_eq!(tier_def(Tier::T1).total_rounds, 6);
    assert_eq!(tier_def(Tier::T8).total_rounds, 24);
    assert_eq!(tier_def(Tier::T8).goals[18], 110_000); // R19 dip
    assert_eq!(tier_def(Tier::T8).goals[23], 460_000); // R24 finale
    assert_eq!(tier_def(Tier::T6).fate_bps, 1000);
    assert_eq!(tier_def(Tier::T7).fate_bps, 2000);
    assert_eq!(tier_def(Tier::T8).fate_bps, 3000);
    assert!(tier_def(Tier::T7).blue_notes);
    assert!(!tier_def(Tier::T6).blue_notes);
}

#[test]
fn test_all_8_clean_rule_bug_fixes() {
    // Bug fix 1: #55 Double Dealer resets AddMoney (round_flag) on round start!
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.jokers.push(Informant::new(55, Edition::None, false));
        st.jokers[0].round_flag = true;
        st.jokers[0].round_aux = 3;
        st.start_round();
        assert!(!st.jokers[0].round_flag);
        assert_eq!(st.jokers[0].round_aux, 0);
    }

    // Bug fix 2: #56 Solitary Crown counts current hand's unscored cards (NOT cumulative played_cards!)
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.jokers.push(Informant::new(56, Edition::None, false));
        // Put 10 cards in played_cards from prior hands — should be IGNORED!
        for i in 0..10 {
            st.played_cards.push(mk_card(100 + i, Suit::Rose, 2));
        }
        st.hand_cards = vec![
            mk_card(1, Suit::Rose, 10),
            mk_card(2, Suit::Feather, 2),
            mk_card(3, Suit::Snowflake, 3),
        ];
        // Play all 3 -> High Card (10), 2 unscored cards -> +8 mult!
        // Base High Card = 10 chips, 1 mult; card 10 = +10 chips -> 20 * (1 + 8) = 180.
        let info = st.step(Action::Play(0b111));
        assert_eq!(info.play_outcome.unwrap().score, 180);
    }

    // Bug fix 3 & 4: #65 Thief accumulates chips & #66 Spy checks face on Sacrifice break as well as Decay!
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.jokers.push(Informant::new(65, Edition::None, false)); // Thief
        st.jokers.push(Informant::new(66, Edition::None, false)); // Spy
        st.consumables.push(18); // Decay
        st.hand_cards = vec![
            mk_card(1, Suit::Rose, 13), // K (face)
            mk_card(2, Suit::Moon, 5),  // 5 (not face)
            mk_card(3, Suit::Moon, 9),
        ];
        st.step(Action::UseWaxSeal {
            slot: 0,
            target_mask: 0b011,
        });
        assert_eq!(st.jokers[0].chips, 40); // 2 cards * 20
        assert!((st.jokers[1].mult_mul - 1.3).abs() < 1e-9); // only 1 face card!

        // Now test Sacrifice break on non-face (should NOT increment Spy, SHOULD increment Thief!)
        let mut broke_non_face = false;
        for seed in 1..200u64 {
            let mut played = [mk_card_ext(
                10,
                Suit::Rose,
                5,
                Insignia::Sacrifice,
                Edition::None,
            )];
            let mut jk = vec![
                Informant::new(65, Edition::None, false),
                Informant::new(66, Edition::None, false),
            ];
            let mut lv = [1u16; 9];
            let mut disc = 3;
            let mut money = 0;
            let mut rng = LcgRandom::new(seed);
            let out = execute_play_scoring(
                &mut played,
                &[],
                &mut jk,
                &mut lv,
                4,
                &mut disc,
                &mut money,
                ZoneStats::default(),
                &mut rng,
            );
            if out.broken_cards == 1 {
                assert_eq!(jk[0].chips, 20);
                assert!((jk[1].mult_mul - 1.0).abs() < 1e-9); // Clean fix: non-face break does NOT trigger Spy!
                broke_non_face = true;
                break;
            }
        }
        assert!(broke_non_face);
    }

    // Bug fix 5: #58 Refreshing Approach increments on manual shop refresh!
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.jokers.push(Informant::new(58, Edition::None, false));
        st.money = 20;
        st.enter_shop();
        assert!(st.step(Action::RefreshShop).valid);
        assert_eq!(st.shop_refresh_count, 1);
        assert_eq!(st.jokers[0].counter, 1);
        assert_eq!(st.refresh_cost, 5);
    }

    // Bug fix 6: #38 The Benevolent persists counter across serialization
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.jokers.push(Informant::new(38, Edition::None, false));
        st.jokers.push(Informant::new(39, Edition::None, false)); // Chaos Summoner
        st.start_round();
        assert_eq!(st.jokers[0].counter, 1);
        let json = serde_json::to_string(&st).unwrap();
        let mut st2: GameState = serde_json::from_str(&json).unwrap();
        assert_eq!(st2.jokers[0].counter, 1);
        st2.start_round();
        assert_eq!(st2.jokers[0].counter, 2);
        assert!((st2.jokers[0].effective_mult_mul() - 1.4).abs() < 1e-9);
    }

    // Bug fix 7: Shop buy checks open slot BEFORE deducting money; Fervour buyable at full slots!
    {
        let mut st = GameState::new(Character::RedRose, Tier::T1, 77);
        st.enter_shop();
        st.money = 50;
        for id in 1..=5u8 {
            st.jokers.push(Informant::new(id, Edition::None, false));
        }
        st.shop_slots[0] = ShopItem::Informant {
            id: 10,
            edition: Edition::None,
            is_fate: false,
        };
        st.shop_slots[1] = ShopItem::Informant {
            id: 11,
            edition: Edition::Fervour,
            is_fate: false,
        };
        // Full slots -> buying Base informant fails WITHOUT losing money!
        assert!(!st.step(Action::BuyShop(0)).valid);
        assert_eq!(st.money, 50);
        // Full slots -> buying Fervour informant SUCCEEDS and expands max slots to 6!
        assert!(st.step(Action::BuyShop(1)).valid);
        assert_eq!(st.jokers.len(), 6);
        assert_eq!(st.max_joker_slots(), 6);
    }

    // Bug fix 8: #67 Assassin lower bound clamped >= 0 (and Lorin starts at +120 mult)
    {
        let mut played = [mk_card(1, Suit::Rose, 10)];
        let mut jk = vec![Informant::new(67, Edition::None, false)];
        let mut lv = [1u16; 9];
        let mut disc = 3;
        let mut money = 0;
        let mut rng = LcgRandom::new(1);
        let zs_big = ZoneStats {
            total_active_cards: 60, // > 52!
            ..Default::default()
        };
        let out = execute_play_scoring(
            &mut played,
            &[],
            &mut jk,
            &mut lv,
            4,
            &mut disc,
            &mut money,
            zs_big,
            &mut rng,
        );
        // Must clamp to 0 bonus (NOT -80 mult!): (10+10)*1 = 20
        assert_eq!(out.score, 20);

        let zs_lorin = ZoneStats {
            total_active_cards: 40,
            ..Default::default()
        };
        let out2 = execute_play_scoring(
            &mut played,
            &[],
            &mut jk,
            &mut lv,
            4,
            &mut disc,
            &mut money,
            zs_lorin,
            &mut rng,
        );
        // (10+10) * (1 + 120) = 2420
        assert_eq!(out2.score, 2420);
    }
}

#[test]
fn test_all_72_informants_execute_and_scale() {
    // Verify every single informant ID 1..=72 has valid metadata and runs through scoring without panicking,
    // plus spot-check permanent scaling of #61 Cajoling, #62 Complete Set, #71 High Stability, #54 Twin, #28 Rhythm.
    for id in 1..=72u8 {
        let def = informant_def(id);
        assert_eq!(def.id, id);
        assert!(def.base_buy >= 3 && def.base_buy <= 8);

        let mut st = GameState::new(Character::RedRose, Tier::T1, 100 + id as u64);
        st.jokers.push(Informant::new(id, Edition::None, false));
        st.start_round();
        let info = st.step(Action::Play(0b11111));
        assert!(info.valid);
    }

    // Permanent scaling verification: #61 Cajoling, #62 Complete Set, #71 High Stability
    {
        let mut played = [
            mk_card(1, Suit::Rose, 2),
            mk_card(2, Suit::Rose, 3),
            mk_card(3, Suit::Rose, 4),
            mk_card(4, Suit::Feather, 5),
            mk_card(5, Suit::Snowflake, 6),
        ];
        let mut jk = vec![
            Informant::new(61, Edition::None, false), // Cajoling: Straight + >=3 Rose -> +50 chips permanent
            Informant::new(62, Edition::None, false), // Complete Set: 5 scored -> +4 mult permanent
        ];
        let mut lv = [1u16; 9];
        let mut disc = 3;
        let mut money = 0;
        let mut rng = LcgRandom::new(1);
        execute_play_scoring(
            &mut played,
            &[],
            &mut jk,
            &mut lv,
            4,
            &mut disc,
            &mut money,
            ZoneStats::default(),
            &mut rng,
        );
        assert_eq!(jk[0].chips, 50);
        assert_eq!(jk[1].mult, 4);
        execute_play_scoring(
            &mut played,
            &[],
            &mut jk,
            &mut lv,
            4,
            &mut disc,
            &mut money,
            ZoneStats::default(),
            &mut rng,
        );
        assert_eq!(jk[0].chips, 100);
        assert_eq!(jk[1].mult, 8);
    }

    // #71 High Stability: 2 non-scoring played cards -> +10 mult permanent
    {
        let mut played = [
            mk_card(1, Suit::Rose, 9),
            mk_card(2, Suit::Moon, 9),
            mk_card(3, Suit::Feather, 2),
            mk_card(4, Suit::Snowflake, 4),
        ];
        let mut jk = vec![Informant::new(71, Edition::None, false)];
        let mut lv = [1u16; 9];
        let mut disc = 3;
        let mut money = 0;
        let mut rng = LcgRandom::new(1);
        execute_play_scoring(
            &mut played,
            &[],
            &mut jk,
            &mut lv,
            4,
            &mut disc,
            &mut money,
            ZoneStats::default(),
            &mut rng,
        );
        assert_eq!(jk[0].mult, 10);
    }
}

#[test]
fn test_all_17_shop_wax_seals_and_no_fission() {
    assert_eq!(SHOP_WAX_SEAL_IDS.len(), 17);
    assert!(!SHOP_WAX_SEAL_IDS.contains(&16));
    assert_eq!(wax_seal_def(4).sell, 3); // Data Leak sell exception!

    // Verify Fission (#16) never drops in 2000 shop refreshes
    let mut st = GameState::new(Character::RedRose, Tier::T8, 999);
    st.money = 1_000_000;
    st.enter_shop();
    for _ in 0..500 {
        for slot in st.shop_slots {
            if let ShopItem::WaxSeal { id } = slot {
                assert_ne!(id, 16);
            }
        }
        st.roll_shop_slots();
    }

    // Verify Data Leak (#4) usable in BOTH Shop and Playing, while card-targeting seals only in Playing!
    st.consumables.clear();
    st.consumables.push(4);
    st.consumables.push(1);
    st.money = 15;
    assert!(st.can_use_wax_seal(0, 0));
    assert!(!st.can_use_wax_seal(1, 0b1)); // Shop -> cannot target hand cards!
    assert!(st.step(Action::UseWaxSeal { slot: 0, target_mask: 0 }).valid);
    assert_eq!(st.money, 30); // +min(15, 20) = +15

    // Verify all 17 shop wax seals execute cleanly in Playing
    for &wid in &SHOP_WAX_SEAL_IDS {
        let mut s = GameState::new(Character::RedRose, Tier::T1, 10 + wid as u64);
        s.jokers.push(Informant::new(16, Edition::None, false)); // Wax Collector
        s.consumables.push(wid);
        let def = wax_seal_def(wid);
        let mask = if def.max_targets == 0 { 0 } else { 1u16 };
        assert!(s.step(Action::UseWaxSeal { slot: 0, target_mask: mask }).valid);
        assert_eq!(s.jokers[0].counter, 1);
    }
}

#[test]
fn test_exact_joker_ordering_solver() {
    // 1. +Mult left of xMult, #50 Ouroboros left of #24 Frugality & #36 Cornered Crown,
    //    PerCard +Mult (#33 Grand Debut) left of #35 Coronation!
    let jokers = vec![
        Informant::new(30, Edition::None, false),  // x3 Straight
        Informant::new(36, Edition::None, false),  // +15 mult if discards >= 2
        Informant::new(35, Edition::None, false),  // x2 on K/Q (PerCard)
        Informant::new(24, Edition::None, false),  // +25*discards chips
        Informant::new(50, Edition::None, false),  // Ouroboros (+1 discard per 2 insignia cards)
        Informant::new(33, Edition::None, false),  // +6 mult on face (PerCard)
    ];
    let ordered = canonical_joker_order(&jokers);
    let pos = |id: u8| ordered.iter().position(|j| j.id == id).unwrap();
    assert!(pos(33) < pos(35)); // PerCard +Mult before Coronation!
    assert!(pos(50) < pos(24)); // Ouroboros before Frugality!
    assert!(pos(50) < pos(36)); // Ouroboros before Cornered Crown!
    assert!(pos(36) < pos(30)); // +Mult before xMult!

    // Verify score is strictly higher with optimal order than reverse order on a K-Q-J-10-9 Straight with 2 insignias!
    let played = [
        mk_card_ext(1, Suit::Rose, 13, Insignia::Bellow, Edition::None),
        mk_card_ext(2, Suit::Feather, 12, Insignia::Bellow, Edition::None),
        mk_card(3, Suit::Snowflake, 11),
        mk_card(4, Suit::Moon, 10),
        mk_card(5, Suit::Rose, 9),
    ];
    let levels = [1u16; 9];
    let zs = ZoneStats::compute([&played, &[], &[], &[]]);
    let best_ord = solve_optimal_joker_order_for_play(&played, &[], &jokers, &levels, 4, 1, zs);
    let best_eval = evaluate_play_analytical(&played, 0b11111, &best_ord, &levels, 4, 1, zs);
    let bad_eval = evaluate_play_analytical(&played, 0b11111, &jokers, &levels, 4, 1, zs);
    assert!(
        best_eval.expected_score > bad_eval.expected_score * 1.5,
        "best={} bad={}",
        best_eval.expected_score,
        bad_eval.expected_score
    );
}

#[test]
fn test_pareto_candidates_and_fair_determinization() {
    let mut st = GameState::new(Character::Argos, Tier::T8, 42); // 10-card hand -> 637 subsets!
    st.jokers.push(Informant::new(54, Edition::None, false)); // Twin Crown
    st.jokers.push(Informant::new(19, Edition::None, false)); // Family Ties
    let cands = generate_pareto_play_candidates(&st, 48);
    assert!(!cands.is_empty() && cands.len() <= 48);
    // Candidates are sorted descending by expected_score
    for w in cands.windows(2) {
        assert!(w[0].eval.expected_score >= w[1].eval.expected_score - 1e-9);
    }

    // Verify determinize_for_mcts preserves exact unordered deck multiset and hides deck order!
    let mut orig_ids: Vec<u16> = st.deck_cards.iter().map(|c| c.id).collect();
    orig_ids.sort();
    let mut mcts_rng = FastRng::new(99999);
    let det = st.determinize_for_mcts(&mut mcts_rng);
    let mut det_ids: Vec<u16> = det.deck_cards.iter().map(|c| c.id).collect();
    assert_ne!(det.deck_cards, st.deck_cards); // shuffled
    assert_ne!(det.base_seed, st.base_seed);   // seed replaced
    det_ids.sort();
    assert_eq!(orig_ids, det_ids); // identical unordered multiset!
}

#[test]
fn test_economy_bind_interest_and_bentham() {
    // Normal character: Bind (+3) counts toward Interest!
    let mut st = GameState::new(Character::RedRose, Tier::T8, 55);
    st.money = 12; // 12 + 3 = 15 -> interest = 3! (Without Bind toward interest it would be 2)
    st.target_score = 10;
    st.hand_cards = vec![
        mk_card(1, Suit::Rose, 13),
        mk_card_ext(2, Suit::Moon, 2, Insignia::Bind, Edition::None),
    ];
    let info = st.step(Action::Play(0b01)); // Play K (wins), hold Bind card!
    assert!(info.round_won);
    assert_eq!(st.phase, Phase::Shop);
    // Expected money = 12 + 3 (Bind) + 3 (T8 round_reward) + 3 (3 hands remaining) + 3 (interest on 15) = 24
    assert_eq!(st.money, 24);

    // Bentham: NO interest, gets +1 per remaining play AND +1 per remaining discard!
    let mut sb = GameState::new(Character::Bentham, Tier::T8, 55);
    sb.money = 25;
    sb.target_score = 10;
    sb.hand_cards = vec![mk_card(1, Suit::Rose, 13)];
    let info_b = sb.step(Action::Play(0b1));
    assert!(info_b.round_won);
    // 25 + 3 (round_reward) + 3 (left hands) + 0 (interest disabled) + (3 hands + 3 discards) = 37
    assert_eq!(sb.money, 37);
}

#[test]
fn test_hand_level_scaling_table() {
    assert_eq!(hand_base_values(HandType::StraightFlush, 1), (100, 10));
    assert_eq!(hand_base_values(HandType::StraightFlush, 3), (180, 20));
    assert_eq!(hand_base_values(HandType::HighCard, 5), (50, 9));
}

#[test]
fn test_seed_cracker_exact_and_predictions() {
    use crate::seed_cracker::{crack_seed, predict_rounds, ShuffleProfile};

    // 1. Argos (10-card opening hand, 52-card deck) with a uint32 seed > MOD!
    let true_u32: u64 = 3_123_456_789;
    let expected_mod = true_u32 % LcgRandom::MOD;
    let st = GameState::new(Character::Argos, Tier::T8, true_u32);
    let opening: Vec<(u8, u8)> = st.hand_cards.iter().map(|c| (c.suit as u8, c.rank)).collect();
    let expected_rem: Vec<(u8, u8)> = st
        .deck_cards
        .iter()
        .rev()
        .map(|c| (c.suit as u8, c.rank))
        .collect();
    let prof = ShuffleProfile::canonical();
    let res = crack_seed(Character::Argos, 10, &opening, &[], &prof, 10, 2).unwrap();
    let found = res
        .matches
        .iter()
        .find(|m| m.base_seed == expected_mod)
        .expect("Argos true seed must be recovered");
    assert_eq!(found.alt_u32_seed, Some(true_u32));
    assert_eq!(found.draw_order, expected_rem);
    assert_eq!(found.next_rounds.len(), 2);

    // 2. RedRose (8-card hand + 4-card extra draw batch) uniquely cracks seed 42
    let mut st2 = GameState::new(Character::RedRose, Tier::T8, 42);
    let opening2: Vec<(u8, u8)> = st2.hand_cards.iter().map(|c| (c.suit as u8, c.rank)).collect();
    let next4: Vec<(u8, u8)> = (0..4)
        .map(|_| {
            let c = st2.deck_cards.pop().unwrap();
            (c.suit as u8, c.rank)
        })
        .collect();
    let expected_rem2: Vec<(u8, u8)> = st2
        .deck_cards
        .iter()
        .rev()
        .map(|c| (c.suit as u8, c.rank))
        .collect();
    let res2 = crack_seed(Character::RedRose, 8, &opening2, &[next4], &prof, 10, 2).unwrap();
    assert_eq!(res2.matches.len(), 1);
    assert_eq!(res2.matches[0].base_seed, 42);
    assert_eq!(res2.matches[0].draw_order, expected_rem2);

    // 3. Lorin (40-card deck, 8-card hand + 3-card draw) cracks seed 0
    let mut st3 = GameState::new(Character::Lorin, Tier::T8, 0);
    let opening3: Vec<(u8, u8)> = st3.hand_cards.iter().map(|c| (c.suit as u8, c.rank)).collect();
    let next3: Vec<(u8, u8)> = (0..3)
        .map(|_| {
            let c = st3.deck_cards.pop().unwrap();
            (c.suit as u8, c.rank)
        })
        .collect();
    let res3 = crack_seed(Character::Lorin, 8, &opening3, &[next3], &prof, 10, 1).unwrap();
    assert!(res3.matches.iter().any(|m| m.base_seed == 0));

    // 4. predict_rounds matches GameState::new Round 1 exactly
    let preds = predict_rounds(42, Character::RedRose, &prof, 1, 2);
    assert_eq!(preds.len(), 2);
    let st4 = GameState::new(Character::RedRose, Tier::T8, 42);
    let mut exp_open4: Vec<(u8, u8)> = st4.hand_cards.iter().map(|c| (c.suit as u8, c.rank)).collect();
    exp_open4.sort_by(|&(s1, r1), &(s2, r2)| {
        let w1 = if r1 == 1 { 14 } else { r1 };
        let w2 = if r2 == 1 { 14 } else { r2 };
        w2.cmp(&w1).then_with(|| s1.cmp(&s2))
    });
    assert_eq!(preds[0].opening_hand, exp_open4);

    // 5. Verified real live-game recording (assets/video.mp4): BaseSeed = 455532886 (3x R1 shuffle)
    let live = ShuffleProfile::live_lua(3);
    let live_preds = predict_rounds(455_532_886, Character::Argos, &live, 1, 1);
    let exp_video_r1: Vec<(u8, u8)> = vec![
        (1, 13), (1, 12), (4, 11), (3, 9), (1, 8),
        (1, 7), (2, 7), (3, 4), (4, 2), (1, 2),
    ];
    // Note: sorted with Lua suit priority [Moon(4), Rose(1), Snowflake(3), Feather(2)]
    assert_eq!(live_preds[0].opening_hand, exp_video_r1);
    // Next 4 drawn after first play: ♣A ♥5 ♠K ♦5; next 2 drawn after discard: ♦A ♦Q
    let next6 = &live_preds[0].draw_order[..6];
    assert_eq!(
        next6,
        &[(2, 1), (1, 5), (4, 13), (3, 5), (3, 1), (3, 12)]
    );
}
