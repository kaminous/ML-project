"""RL environment definition (episodic MDP for summary generation).

  state   s_t : (x, y_<t)  - the Agent-2 serialised input x and the decoded prefix y_<t
  action  a_t : next token from the decoder vocabulary (Agent 3 is the only agent that acts at token level)
  policy      : pi_theta(a_t | x, y_<t) = the BART decoder distribution (reinforcement_learning/policy.py)
  transition  : deterministic, y_{<t+1} = y_<t + a_t; episode ends at <eos> or max_new_tokens
  reward      : 0 at every step, terminal R(x, y) from RewardFunction (sequence-level)

Agents 1 and 2 are NOT learned (they are fixed, deterministic pre-processing that defines x), so this is a
single-agent RL problem on the generator. A true MARL setting would additionally train Agent 1's selection
policy under the same terminal reward (centralised training, decentralised execution); that is NOT implemented
and the project must not claim it.
"""


class SummarizationEnv:
    def __init__(self, reward_fn, max_new_tokens=200):
        self.reward_fn, self.max_new_tokens = reward_fn, max_new_tokens

    def terminal_rewards(self, summaries, rows):
        """rows: dataset rows with 'units' (packed evidence sentences) and 'target' (reference summary)."""
        texts = [[u["text"] for u in r["units"]] for r in rows]
        scores = [[u["score"] for u in r["units"]] for r in rows]
        return self.reward_fn(summaries, texts, scores, [r.get("target") for r in rows])
