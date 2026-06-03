from __future__ import annotations

import json
import math
import tempfile
import wave
from pathlib import Path

import numpy as np

from compose.plan import AnimeBrief, derive_mode_tempo, derive_segment_arousal_ordinal, validate_stage_plan
from review.objective import ObjectivePlan, audio_objective_score


def write_wav(path: Path, sr: int = 22050) -> None:
    duration = 2.0
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    envelope = np.linspace(0.15, 0.95, t.size)
    samples = 0.25 * envelope * np.sin(2 * np.pi * 440.0 * t)
    pcm = np.clip(samples * 32767, -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    brief = AnimeBrief(
        title_working='Smoke Brief',
        genre='癒し 日常',
        tone='warm',
        synopsis='静かな海辺で小さな希望が育つ物語',
        main_characters=[],
        emotional_arc_intended='',
        schema='kikaku_v1',
        slug='smoke_brief',
        title_jp='煙テスト',
        title_reading='けむりてすと',
        logline_jp='静かな海辺で光を待つ',
        sekkai_jp='海辺の町',
        arasuji_jp='静かな海辺から明るいサビへ向かう',
        themes_jp=['癒し', '光'],
    )
    stage_plan = {
        'title': 'Test Theme',
        'target_emotion': 'from quiet wonder to luminous resolve',
        'sections': [
            {'label': 'Intro', 'stage_direction': '静かな海辺、soft piano, sparse and gentle'},
            {'label': 'Verse', 'stage_direction': 'mid energy, warm pulse, small steps forward'},
            {'label': 'Chorus', 'stage_direction': '爆発するサビ, full band, battle-like peak and bright lift'},
        ],
        'lyrics': [
            {'text_japanese': '静かな海辺で 光を待つ', 'reading_kana': 'しずかなうみべで ひかりをまつ'},
            {'text_japanese': '胸の鼓動が 未来へ走る', 'reading_kana': 'むねのこどうが みらいへはしる'},
            {'text_japanese': '高く響け 夢のサビよ', 'reading_kana': 'たかくひびけ ゆめのさびよ'},
        ],
        'caption': 'Japanese anime opening, piano intro to full-band chorus.',
    }
    plan = validate_stage_plan(stage_plan, brief)
    assert plan.derived_from_stage_plan is True
    assert plan.ordinal_proxy is True
    assert plan.mode in {'major', 'minor', 'ambiguous'}
    assert set(plan.tempo_range) == {'min', 'max'}
    assert [seg.arousal_ordinal for seg in plan.arc] == ['low', 'mid', 'peak']

    assert derive_segment_arousal_ordinal('battle 爆発 climax サビ', 1, 3, False) == 'peak'
    assert derive_segment_arousal_ordinal('静か sparse 海辺', 0, 3, False) == 'low'
    battle_brief = AnimeBrief('Battle Smoke', '少年バトル', 'tense', '闇の戦い', [], '', logline_jp='闇の戦い', arasuji_jp='爆発する戦い', themes_jp=['戦い'])
    mode, bucket, _tempo = derive_mode_tempo(battle_brief, 'battle 爆 闇 tension', plan.arc)
    assert mode == 'minor'
    mode, bucket, _tempo = derive_mode_tempo(brief, '静か 海辺 healing 猫 warm', plan.arc)
    assert mode == 'major'

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / 'smoke.wav'
        write_wav(wav)
        objective_plan = ObjectivePlan(
            mode='major',
            tempo_min=100.0,
            tempo_max=130.0,
            arc=(0.2, 0.5, 0.8),
            instrumentation_hints=('piano', 'strings', 'drums'),
            title='Smoke Brief',
            segment_labels=('Intro', 'Verse', 'Chorus'),
            segment_bars=(4, 8, 8),
        )
        first = audio_objective_score(objective_plan, wav)
        second = audio_objective_score(objective_plan, wav)
        assert first.objective['objective_score'] == second.objective['objective_score']
        assert first.objective['arc']['score'] == second.objective['arc']['score']
        assert first.objective['hook']['score'] == second.objective['hook']['score']
        assert first.objective['soundness']['score'] == second.objective['soundness']['score']
        assert 0.0 <= first.objective['objective_score'] <= 1.0

    print('GPU-free deterministic smoke passed')


if __name__ == '__main__':
    main()
