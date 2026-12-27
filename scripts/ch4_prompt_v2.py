"""Opt-in short verification prompts. Keep the original decoder, geometry and action rules."""
import copy
import json
from pathlib import Path

import ch4_review_guard as guard
from ch4_final_three import check

DOUBLE = Path(__file__).with_name('ch4_prompt_v2_double.txt').read_text(encoding='utf8').strip()
SINGLE = """You are a visual verification assistant for zero-shot object navigation. Inspect one RGB image. The requested category is a hypothesis, not evidence.

(1) Visual evidence. Identify the object inside the approximate box in view_1 before comparing it with the target. Ignore nearby objects. Describe visible distinguishing parts in diagnostic_features.

(2) Alternative category. Name the strongest alternative in alternative. State what is missing or ambiguous in limitations. A similar outline or a shared part alone is insufficient.

(3) Decision. Make basis and verdict agree with the object and features you described. If they clearly identify another category, use other_parts and negative. If they clearly identify the target, use target_parts and positive. If the object is ambiguous, cropped beyond recognition, or lacks distinguishing features, use uncertain and unknown. Do not claim positive if your description identifies another category.

(4) Conflict. Set conflict to yes for mixed objects or contradictory evidence within the box and use uncertain and unknown. A clearly identifiable non-target alone is not a conflict. Otherwise use no.

(5) Brevity. Use one English phrase of at most 10 words for each of view_1, diagnostic_features, alternative, and limitations. Do not infer navigation success.

Target category: {target_category}
Pose is forward, left in metres and yaw, pitch in degrees. The box uses pixel left, top, right, bottom."""


def prepare(body, target, count):
    """Adapt an already associated request. Never use the label of a navigation outcome."""
    check(count in (1, 2, 3), 'view count')
    spec = body['response_format']['json_schema']
    check(spec['name'] == ('active_single' if count == 1 else 'review_'+str(count)), 'unexpected schema')
    out = copy.deepcopy(body)
    parts = out['messages'][0]['content']
    check([p['type'] for p in parts] == ['text'] + ['text','image_url']*count, 'unexpected images')
    check('for category '+target+' in ' in parts[0]['text'], 'target mismatch')
    if count == 1:
        text = SINGLE.format(target_category=target)
    else:
        _, sep, pairs = parts[0]['text'].rpartition('not the category. ')
        check(sep and isinstance(json.loads(pairs), list) and json.loads(pairs), 'missing matched pairs')
        prompt = DOUBLE
        if count == 3:
            prompt = (prompt.replace('Compare the two views', 'Compare the three views')
                      .replace('from the two views', 'from different views')
                      .replace('If both views clearly show', 'If all three views clearly show')
                      .replace('view_1, view_2, diagnostic_features', 'view_1, view_2, view_3, diagnostic_features'))
        text = prompt.format(target_category=target, pair_metadata_json=pairs)
    parts[0]['text'] = text
    out['max_tokens'] = 192
    return out


class Controller(guard.Controller):
    prepare_review = staticmethod(prepare)


def install(dst):
    guard.key.oc.reconcile.install(dst, use_latest=True, controller_type=Controller)
