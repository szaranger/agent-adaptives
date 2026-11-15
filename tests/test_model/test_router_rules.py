import unittest

from agent_adaptives.model import EchoModelRunner, ModelRouter, RouteRule


class TestModelRouterRules(unittest.TestCase):
    def test_default_router_rules(self) -> None:
        router = ModelRouter()
        self.assertEqual(router.route("Please be polite and rewrite kindly").target, "adapter")
        self.assertEqual(router.route("make it nicer and friendly").target, "adapter")
        self.assertEqual(router.route("list files in directory").target, "base")

    def test_custom_rules_and_dispatch_fallback(self) -> None:
        router = ModelRouter(
            rules=[RouteRule(name="code", target="adapter", pattern=r"\b(refactor|optimize)\b", priority=10)],
            default_target="base",
        )
        self.assertEqual(router.route("optimize this function").matched_rule, "code")
        self.assertEqual(router.route("what is 2+2").target, "base")
        decision, result = router.dispatch(
            "what is 2+2",
            {"base": EchoModelRunner(model_name="base"), "adapter": EchoModelRunner(model_name="adapter")},
        )
        self.assertEqual(decision.target, "base")
        self.assertEqual(result.model, "base")


if __name__ == "__main__":
    unittest.main()
