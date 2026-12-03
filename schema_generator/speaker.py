"""Checks for customer-authored messages when the description asks for one."""

import re


CUSTOMER_MESSAGE = re.compile(r"고객\s*문의\s*본문|\bcustomer(?:'s)? inquiry (?:body|message)\b", re.IGNORECASE)
AGENT_VOICE = re.compile(
    r"(?:문의|요청)(?:이|가)?\s*접수되었습니다|문의하셨습니다|어떻게\s*하시겠어요"
    r"|(?:확인|처리|환불|안내)해\s*드리겠습니다|해\s*드릴까요|원하시는 조치는"
    r"|^\s*고객님\s*[,，:]|^\s*고객님의\s+"
    r"|(?:무엇을|어떻게)\s*도와\s*드릴\s*수\s*있을까요"
    r"|\b(?:your request has been received|we will (?:look into|refund|assist)|can i help you)\b",
    re.IGNORECASE,
)
REQUEST = re.compile(
    r"주세요|주실\s*수|부탁|요청(?:합니다|\s*(?:드립니다|드려요))"
    r"|주시면\s*감사(?:하겠습니다|합니다)|주시(?:기|길|기를)\s*바랍니다"
    r"|(?:할|받을|될)\s*수\s*있을까요|(?:어떻게|언제).{0,30}[?？]"
    r"|\b(?:please|could you|can you|would you|i (?:need|would like|request))\b"
    r"|\b(?:how|when) (?:can|do|will) i\b",
    re.IGNORECASE,
)
ACTION_REQUIRED = re.compile(r"고객이\s*요청한\s*조치|requested action|desired action", re.IGNORECASE)
SPEAKER_INSTRUCTION = {
    "ko": "고객 본인이 상담원에게 직접 보내는 메시지입니다. 자신의 문제를 설명하고 "
          "마지막에 원하는 조치를 ‘확인해 주세요’처럼 구체적으로 요청하세요.",
    "en": "Write as the customer directly addressing support. State your problem and request the action you want.",
}
CUSTOMER_TITLE = re.compile(r"문의\s*제목|summarizing the customer.s issue", re.IGNORECASE)
ACCOUNT_TOPIC = re.compile(
    r"계정|로그인|비밀번호|가입|인증|프로필|결제\s*(?:정보|주소|수단)"
    r"|\b(?:accounts?|sign[ -]?(?:in|up)|log[ -]?in|password|verification|profile|billing address)\b",
    re.IGNORECASE,
)
AGENT_REPLY = re.compile(r"from a support agent to a customer|상담원\s*답변\s*본문", re.IGNORECASE)
AGENT_NARRATION = re.compile(r"^\s*(?:the\s+)?(?:support\s+)?agent\b", re.IGNORECASE)
HANGUL = re.compile(r"[가-힣]")
ACCOUNT_ISSUES = {
    "verification": re.compile(r"인증|확인\s*(?:번호|코드)|\b(?:verification|authentication|OTP)\b", re.IGNORECASE),
    "password": re.compile(r"비밀번호|암호|\bpassword\b", re.IGNORECASE),
    "billing": re.compile(r"결제\s*(?:정보|주소|수단)|카드\s*정보|\bbilling\b|\bpayment details\b", re.IGNORECASE),
}
NEXT_STEP = re.compile(
    r"\b(?:will|should|next|please|can (?:check|track|contact)|(?:i|we|you)['’]ll)\b"
    r"|예정|해\s*주세요|드리겠습니다",
    re.IGNORECASE,
)
DELIVERY_COMPLETED = re.compile(
    r"\b(?:parcel|package|order|delivery)\s+(?:has\s+|was\s+|has been\s+)?(?:arrived|delivered)\b",
    re.IGNORECASE,
)
DELIVERY_PENDING = re.compile(r"\b(?:when|once|after)\s+(?:the\s+)?(?:parcel|package|order|delivery)"
                              r"\s+(?:is|has been)\s+delivered\b", re.IGNORECASE)


def validate_support_topic(value, description, context, language=None):
    category = context.get("category")
    title = CUSTOMER_TITLE.search(description)
    body = CUSTOMER_MESSAGE.search(description)
    if title and language == "ko" and not HANGUL.search(value):
        raise ValueError("고객 문의 제목을 한국어로 작성하세요. 제품명과 약어는 원문을 쓸 수 있습니다.")
    if category == "account" and (title or body):
        if not ACCOUNT_TOPIC.search(value):
            if language == "ko":
                raise ValueError("계정 분류에 맞게 로그인, 비밀번호, 가입 또는 인증 관련 문의를 작성하세요.")
            raise ValueError("Keep the account category: describe an account, sign-in, password or verification issue.")
        subject = context.get("subject")
        if body and isinstance(subject, str):
            topics = [key for key, pattern in ACCOUNT_ISSUES.items() if pattern.search(subject)]
            if len(topics) == 1 and not ACCOUNT_ISSUES[topics[0]].search(value):
                if language == "ko":
                    raise ValueError(f"제목({subject})과 같은 문제를 설명하고 관련 조치를 요청하세요.")
                raise ValueError(f"Describe the issue in the title ({subject}) and ask for a related action.")
    agent_reply = AGENT_REPLY.search(description)
    if agent_reply and AGENT_NARRATION.search(value):
        raise ValueError("Address the customer directly as the support agent. Use I or we for the agent.")
    if category == "delivery" and agent_reply:
        if DELIVERY_COMPLETED.search(value) and DELIVERY_PENDING.search(value):
            raise ValueError("Use one delivery status. Do not say the parcel arrived and is still awaiting delivery.")
        if "what will happen next" in description.casefold() and not NEXT_STEP.search(value):
            raise ValueError("State the next action or follow-up after reporting the delivery status.")


def validate_customer_message(value, description):
    if AGENT_VOICE.search(value):
        raise ValueError("Write as the customer making the request, without an agent response or intake status.")
    if ACTION_REQUIRED.search(description) and not REQUEST.search(value):
        raise ValueError("Include a direct request or question about the action the customer wants.")
