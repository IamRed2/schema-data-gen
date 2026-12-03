import unittest

from schema_generator.speaker import validate_customer_message, validate_support_topic


class SupportSemanticsTest(unittest.TestCase):
    def test_korean_direct_request_and_agent_voice(self):
        description = "고객이 요청한 조치"
        validate_customer_message("배송 예정일을 확인해 주시기 바랍니다.", description)
        with self.assertRaisesRegex(ValueError, "agent response"):
            validate_customer_message("무엇을 도와드릴 수 있을까요? 확인 부탁드립니다.", description)

    def test_agent_can_use_a_contraction_but_not_narrate_in_third_person(self):
        description = "Write one sentence from a support agent to a customer explaining what will happen next."
        validate_support_topic("Your parcel is in transit and we'll update you tomorrow.", description,
                               {"category": "delivery"})
        with self.assertRaisesRegex(ValueError, "directly"):
            validate_support_topic("The agent checked your order and will update you tomorrow.", description,
                                   {"category": "delivery"})

    def test_korean_title_accepts_mixed_product_name(self):
        description = "고객 문의 제목."
        with self.assertRaisesRegex(ValueError, "한국어"):
            validate_support_topic("verification issue", description, {"category": "account"}, "ko")
        validate_support_topic("MyApp 인증 오류", description, {"category": "account"}, "ko")

    def test_account_body_tracks_detectable_title_topic(self):
        description = "고객 문의 본문."
        context = {"category": "account", "subject": "인증 오류"}
        with self.assertRaisesRegex(ValueError, "같은 문제"):
            validate_support_topic("결제 정보를 확인해 주세요.", description, context, "ko")
        validate_support_topic("인증 번호를 다시 보내 주세요.", description, context, "ko")

    def test_delivery_reply_mentions_next_step_when_requested(self):
        description = "Write one sentence from a support agent to a customer explaining what will happen next."
        with self.assertRaisesRegex(ValueError, "next action"):
            validate_support_topic("I checked the tracking and the parcel is still in transit.",
                                   description, {"category": "delivery"})
        validate_support_topic("The parcel is in transit. We will send an update tomorrow.",
                               description, {"category": "delivery"})

    def test_account_title_rejects_rent_and_accepts_account_issue(self):
        description = "문의 제목. 문의 분류와 관련된 고객의 문제를 요약합니다."
        with self.assertRaisesRegex(ValueError, "account category"):
            validate_support_topic("월세 납부 유예 요청", description, {"category": "account"})
        validate_support_topic("비밀번호 재설정", description, {"category": "account"})

    def test_delivery_reply_rejects_conflicting_statuses(self):
        description = "Write one sentence from a support agent to a customer."
        with self.assertRaisesRegex(ValueError, "one delivery status"):
            validate_support_topic(
                "I checked that the parcel arrived. You will receive a notification when the parcel is delivered.",
                description,
                {"category": "delivery"},
            )
        validate_support_topic("I checked the tracking and will notify you when the parcel is delivered.",
                               description, {"category": "delivery"})
