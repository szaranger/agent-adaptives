import unittest

from agent_adaptives.behavior.review import ReviewDecision, review_skill
from agent_adaptives.common.schemas import SkillDraft


class TestBehaviorScaffold(unittest.TestCase):
    def test_review_skill_approved(self) -> None:
        draft = SkillDraft(name="fix-imports", description="Resolve missing import errors")
        skill = review_skill(draft, ReviewDecision(approved=True, reason="Works on repeated failures"))
        self.assertIsNotNone(skill)
        self.assertEqual(skill.name, "fix-imports")
        self.assertTrue(skill.approved)
        self.assertEqual(skill.approved_reason, "Works on repeated failures")


if __name__ == "__main__":
    unittest.main()
