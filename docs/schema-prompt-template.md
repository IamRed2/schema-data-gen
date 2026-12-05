# AI로 JSON Schema 만들기

아래 프롬프트를 복사해 대괄호 안의 내용만 바꾸고 AI에 입력합니다. 생성된 결과를 `.schema.json` 파일로 저장하면 바로 사용할 수 있습니다.

## 한국어 템플릿

```text
아래 요구사항에 맞는 JSON Schema를 작성해줘.

데이터 목적: [예: 게임 인벤토리에서 쓸 아이템 데이터]
생성할 데이터의 대상 또는 상황: [예: 침몰선을 탐사하는 생존 게임]
출력 언어: [한국어 또는 영어]
원하는 데이터 개수: [예: 1000]
필요한 필드와 조건:
[예:
- item_type: 도구, 방어구, 소모품 중 하나
- item_name: 인벤토리에 표시할 짧고 자연스러운 아이템 이름
- item_note: 용도와 거래 가능 여부를 알리는 한 문장
- tradeable: 거래 가능 여부
- value: 5에서 100 사이의 5 단위 정수
]

요구사항:
- JSON Schema Draft 2020-12 형식으로 작성해줘.
- 설명이 필요한 필드에는 description을 넣어줘. 설명에는 값의 의미, 사용 위치, 문장에 포함할 내용을 구체적으로 적어줘.
- 이름과 타입만으로 의미가 분명한 단순 필드는 설명을 생략해도 돼.
- 범위, 길이, 선택 값은 minimum, maximum, minLength, maxLength, enum 같은 표준 키워드로 표현해줘.
- 객체의 examples에는 실제로 생성될 법한 완전한 예시를 10개 이상 넣어줘.
- 각 예시는 같은 객체 안에서 서로 관련된 값이 일치하게 작성해줘. 예를 들어 분류, 이름, 설명, 상태가 서로 모순되면 안 돼.
- 필드 description과 examples는 출력 언어에 맞춰 작성해줘.
- 필수 필드에는 required를 지정하고, 별도 요청이 없으면 additionalProperties는 false로 해줘.
- 결과는 유효한 JSON Schema 객체 하나만 출력해줘. Markdown 코드 펜스나 설명은 붙이지 마.
```

## English template

```text
Create a JSON Schema for the requirements below.

Data purpose: [e.g. game inventory items]
Domain or situation: [e.g. a survival game about exploring shipwrecks]
Output language: [Korean or English]
Expected generation volume: [e.g. 1000]
Required fields and constraints:
[e.g.
- item_type: one of tool, armor, or consumable
- item_name: a short, natural item name shown in the inventory
- item_note: one sentence describing its use and whether it can be traded
- tradeable: whether the item can be traded
- value: an integer from 5 to 100 in increments of 5
]

Requirements:
- Use JSON Schema Draft 2020-12.
- Add descriptions to fields whose meaning or expected content may be ambiguous. State what the value means, where it appears, and what its text should contain.
- You may omit descriptions for simple fields whose names and types are self-explanatory.
- Express enforceable ranges, lengths, and choices with standard keywords such as minimum, maximum, minLength, maxLength, and enum.
- Include at least 10 realistic, complete object examples in the root examples array.
- Keep related values consistent within each example. For example, the category, name, description, and status must not contradict each other.
- Write descriptions and examples in the requested output language.
- Mark required fields with required. Unless requested otherwise, set additionalProperties to false.
- Return exactly one valid JSON Schema object. Do not include Markdown fences or explanatory text.
```

## 템플릿 사용 요령

- 출력 언어는 생성할 문장이나 단어의 언어입니다. 프롬프트를 쓴 언어와 다르게 지정할 수 있습니다.
- 자유로운 문장보다 코드에서 검사할 수 있는 조건은 스키마 키워드로 지정합니다. 예를 들어 가격 범위는 `minimum`과 `maximum`으로 표현합니다.
- 필드 설명은 “필드가 무엇인지”에 더해 “어디에 표시되는지”와 “어떤 내용을 담아야 하는지”를 적으면 생성 결과가 더 구체적입니다.
- 예시는 기본 `--fast` 생성 모드에서도 사용됩니다. 이 모드는 설명을 읽어 새 문장을 쓰지 않고, 스키마 규칙과 예시에 있는 값을 사용합니다. 다양한 문구가 필요하면 분야별 예시를 늘립니다.
- AI가 만든 스키마를 저장한 다음 프로젝트의 기본 생성 모드로 소량 생성해 문장 품질과 의미를 확인합니다. 형식은 `py generate.py <스키마 파일> --count 5 --seed 42 --out outputs/preview.json`으로 확인할 수 있습니다.
