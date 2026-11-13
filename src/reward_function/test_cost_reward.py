class TestCostReward:
    """Reward function that penalises the number (or cost) of ordered tests.

    When ``single_cost=True``, every test incurs the same flat penalty.
    When ``False``, ``test_cost`` should be a dict mapping test names to
    individual costs.

    ``charge_invalid=False`` (round 3, variant A_fix) charges nothing to a failed episode, i.e. one
    that ended without a diagnosis. With the default ``True`` (LA-CDM's behaviour), when every
    rollout of a patient fails, the rollout that failed before ordering any test scores highest, so
    GRPO rewards failing early.
    """

    __name__ = "TestCostReward"

    def __init__(
        self,
        test_cost: float | dict[str, float] = -0.1,
        single_cost: bool = True,
        charge_invalid: bool = True,
    ) -> None:
        self.test_cost = test_cost
        self.single_cost = single_cost
        self.charge_invalid = charge_invalid

    def _cost(self, test_list: list[str]) -> float:
        if self.single_cost:
            return self.test_cost * len(test_list)
        return sum(self.test_cost[test] for test in test_list)

    def __call__(
        self,
        prompts: list,
        completions: list,
        provided_tests: list[list[str]],
        diagnosis: list[str | None] | None = None,
        **kwargs,
    ) -> list[float]:
        if diagnosis is None:
            diagnosis = [""] * len(provided_tests)  # unknown: treat every episode as completed
        rewards = []
        for test_list, dx in zip(provided_tests, diagnosis):
            failed = dx is None
            rewards.append(0.0 if (failed and not self.charge_invalid) else self._cost(test_list))
        return rewards
