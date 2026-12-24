"""Live, local YOLOv7 / MobileSAM and request-bound Qwen station verification."""
import base64
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from ch4_assoc_env import check, digest, load, save, sha
import ch4_sector_live as live


class Sensors:
    def __init__(self, run, chat, vision, out):
        self.chat, self.out, self.calls = chat, out, []
        self.model = 'Qwen/Qwen3.5-9B'
        settings = load(chat/'ready.json')['env']
        url = urlparse(settings['OPENAI_BASE_URL'])
        check(url.scheme=='http' and url.hostname=='127.0.0.1' and url.port
              and settings['BELIEFMAPNAV_LLM_MODEL']==self.model, 'expected local Qwen 9B')
        self.port = url.port
        known = {}
        for folder, h in load(run/'single_env.json')['service_snapshots'].items():
            path = Path(folder)/'plan.json'
            check(digest(path)==h, 'source service plan changed')
            doc = load(path)
            if 'ports' in doc:
                known.update(doc['ports'])
            elif 'model' in doc:
                now = load(chat/'plan.json')
                check(all(doc[k]==now[k] for k in ('model','script','backend','dtype','packages')),
                      'Qwen service mismatch')
        plan = load(vision/'plan.json')['ports']
        ports = load(vision/'ready.json')['env']
        for key, env in [('yolov7','YOLOV7_PORT'),('sam','SAM_PORT')]:
            check(int(plan[key]['port'])==int(ports[env]) and
                  all(plan[key][k]==known[key][k] for k in ('module_sha','weight_sha')),
                  key+' service mismatch')
        # Bind only the VLM subpackage to the reference perception client code.
        # The policy, transforms and PointNav must stay in the restored workspace.
        import vlfm.vlm
        original = vlfm.vlm.__path__
        try:
            vlfm.vlm.__path__ = [str(Path(plan['yolov7']['module']).parent)]
            from vlfm.vlm import yolov7, sam, server_wrapper
        finally:
            vlfm.vlm.__path__ = original
        for key, mod in [('yolov7',yolov7),('sam',sam)]:
            check(digest(mod.__file__)==plan[key]['module_sha'], 'unexpected '+key+' client')
        codec = digest(server_wrapper.__file__)
        check(codec=='519b3680ba6d34d27dccdcc17544884e195d2b6bfd5b01357c6a39096d2a8e2b',
              'unexpected image codec')
        self.detector = yolov7.YOLOv7Client(int(ports['YOLOV7_PORT']))
        self.segmenter = sam.MobileSAMClient(int(ports['SAM_PORT']))
        self.settings = dict(chat=str(chat), vision=str(vision), model=self.model, port=self.port,
            chat_sha=digest(chat/'plan.json'), vision_sha=digest(vision/'plan.json'),
            codec_sha=codec, weights={k:plan[k]['weight_sha'] for k in ('sam','yolov7')})
        save(out/'sensors.json', self.settings)

    def infer(self, rgb, target):
        # The clients already JPEG-encode the input. Never encode a second time.
        image = np.ascontiguousarray(rgb)
        boxes = live.detections(self.detector.predict(image), target)
        for box in boxes:
            mask = self.segmenter.segment_bbox(image.copy(), box['box']) > 0
            check(mask.shape==image.shape[:2], 'unexpected SAM mask dimensions')
            box['mask'] = mask
        return boxes

    def send(self, raw):
        body = json.loads(raw)
        check(body['model']==self.model, 'unexpected model')
        images = [sha(base64.b64decode(part['image_url']['url'].split(',',1)[1], validate=True))
                  for message in body['messages'] for part in message['content']
                  if part['type']=='image_url']
        before = set(self.chat.glob('call_*.json'))
        answer = live.call(self.port, '/v1/chat/completions', raw, timeout=600)
        files = [f for f in self.chat.glob('call_*.json') if f not in before
                 and answer.get('id')=='chatcmpl-local-'+str(int(f.stem[5:]))]
        check(len(files)==1, 'no unique new local inference receipt')
        record = load(files[0])
        check(record['request_sha']==sha(raw) and record['images']==images and record['reply']==answer,
              'receipt does not match exact request, image sequence and response')
        receipt = dict(record, source=str(files[0]), source_sha=digest(files[0]))
        save(self.out/('qwen_%03d.json'%(len(self.calls)+1)),receipt)
        self.calls.append(receipt)
        return answer
