# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

Korea Times AI Styler — 기사(한글/영문)를 영어로 번역한 뒤 Korea Times 스타일 가이드에 맞춰 LLM으로 교정하는 풀스택 서비스.
- `backend/`: FastAPI + SQLAlchemy(async) + Alembic + PostgreSQL, Python 3.12, 패키지 관리는 `uv`
- `frontend/`: React 18 + Vite 6 + TypeScript + Tailwind 4 + Radix(shadcn 스타일 `components/ui`), Atomic Design(`atoms/molecules/organisms`)
- 루트 `style_guides.json`: DB `style_guides` 테이블 시드 데이터 (UI 표시 및 히스토리의 "적용된 스타일 가이드" 연결용)

## 주요 명령어

```bash
# 전체 스택 (루트에서, .env.example → .env 복사 후)
docker compose up -d --build                       # 개발: frontend :80, backend :8080, postgres :5432
docker compose -f docker-compose.prod.yml up -d --build   # 운영: DB 컨테이너 없음(RDS 사용)

# Backend (backend/ 에서 실행 — config.py가 env_file="../.env"를 cwd 기준으로 읽음)
uv sync
uv run alembic upgrade head
uv run alembic revision --autogenerate -m "message"   # 마이그레이션 파일명은 YYYY-MM-DD_slug.py 형식
uv run uvicorn app.main:app --reload --port 8080
uv run python manage.py create-admin -n NAME -e EMAIL -p PASSWORD
uv run python manage.py import-styleguides -f ../style_guides.json --mode skip
uv run ruff check app
uv run pytest tests/test_x.py::test_name            # 단일 테스트

# Frontend (frontend/ 에서)
npm install && npm run dev        # :3000
npm run build                     # 출력: build/
VITE_USE_MOCK_API=true npm run dev   # 백엔드 없이 src/mock/* 응답 사용
```

테스트 현황: `backend/tests/`에는 `conftest.py`(in-memory SQLite + `get_db` override + httpx `AsyncClient` fixture)만 있고 실제 테스트 파일은 없다. 또한 `pytest.ini`의 섹션 헤더가 `[tool:pytest]`(setup.cfg 문법)라서 pytest가 이 설정을 무시한다 — async 테스트를 추가하려면 헤더를 `[pytest]`로 고쳐야 `asyncio_mode = auto`가 적용된다. 프론트엔드에는 lint/test 스크립트가 없다.

## 아키텍처

### 요청 흐름
1. CMS가 `POST /articles/save`로 기사를 먼저 저장 (`news_key` + `category`가 unique).
2. 프론트가 `POST /articles/correct/stream`(SSE) 호출. `news_key`가 `local-`로 시작하지 않으면 저장된 Article이 없을 때 400 — 저장 선행이 코드로 강제된다. `local-` 키는 로컬 모드(DB 기사 검증/SEO 저장 생략).
3. 스트림 단계: 번역(`translating` → `translation_complete`) → 스타일 적용(`applying_style`) → `delta` 청크 → `sentence_corrections`/`analysis` → `TextCorrectionHistory` 저장(+ `TextCorrectionHistoryStyle`로 적용 규칙 연결) → `data: [DONE]`.
4. 사용자 식별은 인증 토큰이 아니라 `X-User-Id` / `X-User-Email` 헤더 → `resolve_actor_user`가 `get_or_create_user`로 처리. 매칭되는 사용자가 없으면 비밀번호 없는 사용자를 새로 만들며, 헤더가 아예 없으면 요청마다 `guest_<random>@local` 사용자가 생성된다.

### 카테고리
`ArticleCategory` enum: `TITLE`, `BODY`, `CAPTION`, `SEO` (DB enum은 대문자, 입력은 대소문자 무관하게 정규화). 카테고리에 따라 분기가 많다:
- `TITLE`/`SEO`: `translate_title`(단일 패스, 이미 영어면 번역 생략)
- `BODY`/`CAPTION`: `service.translate_text`(일반 번역 파이프라인, `TRANSLATION_PROVIDER`로 openai/deepl 선택)
- `SEO`: 교정 대신 `service.gpt_generate_title`로 편집 제목 + SEO 제목 최대 3개 생성

### 교정 엔진 (설정 플래그로 선택)
엔드포인트 이름이 엔진을 보장하지 않는다. `app/articles/router.py` 기준:

| 엔드포인트 | 엔진 |
|---|---|
| `/correct/stream` (프론트 기본) | `GPT5_V2_ENABLED`면 v2, 아니면 `service.call_ai_correction_stream`(→ `USE_OPENAI`/`USE_GEMINI`/`USE_AI_SERVER` 순 분기) |
| `/correct/openai-stream` | `GPT5_V2_ENABLED`면 **v2**, 아니면 `services/openai_correction`(v1) |
| `/correct/gpt5v2-stream` | 항상 v2 |
| `/correct/gemini-stream` | 항상 `services/gemini_correction` (v2 미사용) |

v2는 모두 `services/gpt5v2_correction.call_gpt5v2_correction_stream`을 거친다. docker-compose는 `GPT5_V2_ENABLED=true`로 설정한다.

**GPT-5 v2 파이프라인** (`services/gpt5v2/`, 핵심 로직):
- `AIStylerGPT5Sentence.correct_article` (`ai_styler_gpt5.py`): 텍스트를 `[TITLE]…[/TITLE][BODY]…[/BODY][CAPTION]…[/CAPTION]` 태그로 감싸 컴포넌트 추출 → 문장 분할/번호 부여(T1, B3 등 sentence_id) → LLM 위반 검출 + 교정 → 로컬 약어·A42 등 강제 규칙 적용 → **`RuleBasedCorrector`(정규식) 후처리** → 정규식 교정을 sentence_id로 역매핑.
- v2 styler는 항상 `AIStylerGPT5_3Experts`(위 클래스를 상속)이며 `_get_styler_v2()`가 프로세스 단위 싱글턴으로 만든다. Expert 분리는 **엔드포인트와 무관한 전역 설정** `GPT5_V2_USE_EXPERT_SPLIT` 하나로 결정된다. true면 본문 3개/캡션 2개 expert 그룹(`body_expert_groups.json`, `caption_expert_groups.json`)으로 병렬 검출하고, false(기본값: `config.py`, `.env.example`)면 부모 클래스의 단일 호출 검출을 쓴다. 코드 주석의 "기본 True"는 실제와 다르고, "2-Expert Caption Detection 모드 활성화" 로그는 분리가 꺼져 있어도 찍히니 로그로 판단하지 말 것.
- 모델 이름이 gemini 계열이면 같은 클래스가 Gemini로 호출한다(`_use_gemini`).

**스타일 규칙 소스가 둘로 나뉘어 있음 — 규칙 수정 시 주의:**
- `services/gpt5v2/gpt_style_guide.json`: LLM이 쓰는 규칙(H=headline, A=article/body, C=caption 접두 ID). `metadata.excluded_regex_rules`에 있는 규칙은 LLM 프롬프트에서 제외되고 `rule_based_corrector.py`의 `_apply_<id>_*` 메서드가 정규식으로 처리한다. 규칙을 LLM↔정규식 사이에서 옮기면 두 곳을 함께 수정해야 한다.
- 루트 `style_guides.json` → DB `style_guides` 테이블: 교정 결과의 rule_id를 DB 스타일 가이드와 매칭해 히스토리/UI에 표시하는 용도. 테이블이 비어 있을 때만 시드된다(entrypoint와 앱 lifespan 둘 다).
- 날짜 관련 교정은 `date_constants.py`와 기사 날짜(KST) 컨텍스트를 사용한다. 컨테이너/앱 TZ는 `Asia/Seoul`로 고정.

### 디버깅
`OPENAI_DUMP_PROMPTS` / `GPT5_V2_DUMP_PROMPTS`가 true면 실제 프롬프트가 `logs/openai_prompts`, `logs/gpt5v2`에 덤프된다(개발 compose는 기본 활성, `./logs/openai_prompts`에 마운트). 프롬프트/규칙 변경 효과를 확인할 때 먼저 이 덤프를 본다.

### Backend 모듈 구조
도메인별 `router.py` / `service.py` / `models.py` / `schemas.py` (`articles`, `styleguides`, `users`, `auth`). 새 모델은 `app/db_models.py`에 import를 추가해야 SQLAlchemy relationship 해석과 Alembic autogenerate에 잡힌다. `app/articles/service.py`와 `router.py`는 매우 크며(각 1~2천 줄) 레거시 엔진 경로와 v2 경로가 공존한다.

### Frontend
대부분의 화면 로직이 `src/App.tsx` 한 파일에 있다(라우터 없음, URL 쿼리를 직접 해석). API 호출과 SSE 파싱(`fetch` + `ReadableStream`)은 `src/api/client.ts`에 모여 있고 `VITE_USE_MOCK_API`, `VITE_API_BASE_URL`로 동작이 바뀐다. 빈 값이면 상대경로로 호출하고 Nginx가 `backend:8080`으로 프록시한다. Vite dev(:3000)에서 백엔드를 따로 띄우면 `VITE_API_BASE_URL=http://localhost:8080`으로 설정한다. `vite.config.ts`의 `pkg@version` alias들은 Figma 생성 코드 import 호환용이다. `@` → `src`.

배포 이미지는 `frontend/nginx.docker.conf`를 쓴다(`nginx.conf`가 아님). API 프록시 대상은 정규식 `^/(api/|articles|styleguides|seo|auth|users)`로 정해져 있고 SSE 때문에 `proxy_buffering off`가 걸려 있다. **새 API 접두사를 추가하면 이 정규식도 함께 고쳐야** 운영에서 SPA `index.html`로 빠지지 않는다.

### CMS 연동 계약 (깨지기 쉬운 부분)
AI Styler는 CMS에 iframe이나 팝업으로 열린다. 아래 문자열·형식을 바꾸면 CMS 쪽 코드도 함께 바꿔야 한다.
- **진입 URL:** `/?category=<cat>&article_id=<id>&userId=<id>` (`articleId`, `text`, `translator=1`/`mode=translator`도 인식). `articles_translator`/`translator` 카테고리는 `category=articles&translator=1`로 URL이 정규화된다.
- **카테고리 매핑:** 백엔드 schemas의 `field_validator`가 단수·복수를 모두 받는다. `headline(s)`/`title`→TITLE, `article(s)`→BODY, `caption(s)`→CAPTION, `seo`→SEO, `articles_translator`→BODY.
- **사용자:** URL의 `userId`가 `x-user-id` 헤더로 전달된다. 기사 API에는 JWT가 걸려 있지 않으며, JWT를 일괄 적용하면 CMS 연동이 깨진다.
- **결과 반영:** `App.tsx`가 `window.parent`(iframe) 또는 `window.opener`(팝업)로 `postMessage({ type, payload: [{ original, styled }, ...] }, "*")`를 보낸다. payload는 문단 단위다. `type`은 `STYLED_HEADLINES_RESULT`, `STYLED_ARTICLES_RESULT`, `STYLED_CAPTIONS_RESULT`, `STYLED_ARTICLES_TRANSLATOR_RESULT`, `STYLED_SEO_RESULT` 중 하나다.

운영 환경 비교 결과와 운영 체크아웃에만 남아 있는 미반영 작업(스타일가이드 JSON 배열 정규화 마이그레이션, SEO 모델 폴백 변경 등)은 `docs/AIStyler-Handoff.md`(PR #3)에 정리되어 있다.

## 배포
AWS EC2 배포 절차는 `AWS_EC2_설치가이드.md` 참고. 운영 `.env`는 `DATABASE_URL`(asyncpg) 외에 entrypoint의 `pg_isready` 대기용 `POSTGRES_HOST/PORT/USER`와 RDS용 `POSTGRES_SSLMODE=require`가 필요하다.
