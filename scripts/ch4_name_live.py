"""Deploy the goal-disclosed open-name experiment in the associated review branch only."""
from ch4_blind_control import visible
from ch4_blind_review import blind, judge
import ch4_prompt_v2
import ch4_review_guard as guard


def prepare(body,target,count):
    # The intermediate adapter retains the exact per-image metadata and pair metrics.
    # No previous model response, trial history, ground truth or outcome enters a request.
    packet=visible(blind(ch4_prompt_v2.prepare(body,target,count)),target)
    assert packet['messages'][0]['content'][1:]==body['messages'][0]['content'][1:]
    return packet


class Controller(guard.Controller):
    prepare_review=staticmethod(prepare)

    def parse_review(self,reply,body):
        return judge(reply,body,self.plan_doc.target)


def install(dst):
    guard.key.oc.reconcile.install(dst,use_latest=True,controller_type=Controller)
