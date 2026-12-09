# Korea Times AI Styler 개발 인수인계

## 작업 목표와 기준 버전

개인 PC의 개발 환경에서 기존 CMS 연동을 재현하고 API 추가·개선을 작업한다. GitHub 기본 브랜치는 [kwh8121/AIStyler](https://github.com/kwh8121/AIStyler)의 `main`이다. 비교 시 GitHub HEAD는 `297f636`(날짜 후처리 추가), 운영 머신의 Git HEAD는 `94de961`이었다. 운영 체크아웃에만 있는 커밋은 없었으며 원격에만 한 커밋이 있었다. 원격 커밋은 GPT-5 v2 날짜 규칙과 교정 로직, OpenAI·Gemini 서비스, 프롬프트 및 설정을 변경했다.

이 문서의 API와 화면은 저장소 소스 기준이다. 실제 운영 컨테이너의 빌드 커밋, 외부 공개 경로, DB 마이그레이션 상태는 확인되지 않았다. 운영 머신의 설정·파일·서비스는 변경하지 않았다.

## 개인 PC에서 시작

1. 개발 PC에서 원격 저장소를 클론한다. 접근 권한이 필요하면 해당 GitHub 계정으로 인증한다.

   ```bash
   git clone https://github.com/kwh8121/AIStyler.git
   cd AIStyler
   git log -1 --oneline
   git switch -c feature/api-improvements
   cp .env.example .env
   ```

2. 개인 PC의 `.env`에 개발 DB 및 테스트용 API 자격 증명을 설정한다. 호스트에서 백엔드를 직접 실행하는 경우와 Compose 내부에서 실행하는 경우에 맞춰 DB 호스트를 지정한다. 실제 CMS 기사 대신 테스트용 자료를 사용한다.
3. 전체 환경은 개인 PC에서 `docker compose up -d --build`로 시작한다. 기본 포트는 프런트엔드 80, 백엔드 8080, PostgreSQL 5432다. 백엔드의 `/health`, `/docs`, `/openapi.json`으로 기동과 API 계약을 확인한다.
4. 직접 개발 시 `backend/`에서 `uv sync`, `uv run alembic upgrade head`, `uv run uvicorn app.main:app --host 127.0.0.1 --port 8080`을 실행한다. 마이그레이션 대상은 개발 DB로 확인한다. `frontend/`에서 `npm install`, `npm run dev`를 사용한다. Vite 개발 포트는 3000이다. 백엔드를 별도로 띄우면 프런트엔드의 `VITE_API_BASE_URL=http://localhost:8080`과 백엔드 CORS 설정을 확인한다.
5. 변경 범위와 기존 호출자를 확인한 뒤 구현한다. 백엔드는 `uv run pytest`, 프런트엔드는 `npm run build`로 확인한다. 빌드 산출물은 `frontend/build/`에 생성된다. 프런트엔드에는 전용 테스트·린트·타입체크 스크립트가 없다. 백엔드 테스트는 인메모리 SQLite와 ORM 메타데이터를 사용하므로 Alembic 변경은 별도 개발용 PostgreSQL에서 검증한다.

## 구조와 API

FastAPI 진입점은 `backend/app/main.py`다. 기사 API의 요청·응답은 `backend/app/articles/schemas.py`, 경로는 같은 디렉터리의 `router.py`, AI 제공자 연결과 교정 로직은 `service.py` 및 `services/`에 있다. 스타일가이드 경로와 저장 로직은 `backend/app/styleguides/`에 있다. 프런트엔드의 API 호출, SSE 파싱 및 타입은 `frontend/src/api/client.ts`와 `types.ts`에 있다.

| 기능 | 소스에 정의된 경로 | 연결 화면·용도 |
|---|---|---|
| 기사 저장·조회 | `POST /articles/save`, `GET /articles/{article_identifier}` | CMS 기사 불러오기와 교정 전에 원문 저장 |
| 교정 SSE | `POST /articles/correct/stream` | 기본 교정 화면에서 사용 |
| 제공자별 교정 SSE | `POST /articles/correct/openai-stream`, `POST /articles/correct/gemini-stream`, `POST /articles/correct/gpt5v2-stream` | 서버의 별도 경로. 기본 화면의 클라이언트는 `/correct/stream`을 사용 |
| 번역 | `POST /articles/translate` | 본문 번역 탭 |
| SEO 제목 | `POST /articles/seo`, `POST /articles/{news_key}/seo` | SEO 제목 생성 |
| 이력 | `GET /articles/{news_key}/history`, `GET /articles/{news_key}/{category}/history`, `POST /articles/history/restore` | 변경 이력 조회 및 복원 |
| 스타일가이드 | `GET /styleguides/`, `GET /styleguides/{style_id}` | 가이드 팝업과 세부 조회 |
| 스타일가이드 관리 | `POST /styleguides/`, `PATCH`·`DELETE /styleguides/{style_id}`, `POST /styleguides/{style_id}/restore`, `POST /styleguides/bulk`, `POST /styleguides/import-json` | 관리자 권한 필요 |
| 인증·사용자 | `POST /auth/login`, `POST /auth/refresh`, `/users/` 및 `/users/me` 등 | 권한은 각 라우트의 의존성 확인 |
| 상태 확인 | `GET /health` | 백엔드 상태 확인 |

## 화면과 CMS 계약

React 18/Vite 단일 앱이다. 별도 라우터 없이 `frontend/src/App.tsx`에서 URL을 해석한다. 예시 경로는 `/?category=headlines&article_id=test-123&userId=test-editor`이다. `articleId`도 인식하며 `text`로 초기 텍스트를 받을 수 있다.

- `TextEditorSection.tsx`는 제목·본문·캡션의 입력과 결과를 표시한다. 본문에서는 번역 탭을 점검한다. `SeoTitleSection.tsx`는 SEO 제목 생성, `HistorySidebar.tsx`는 이력·복원, `StyleGuidePopup.tsx`는 스타일가이드, `LoadingModal.tsx`는 처리 상태에 연결된다. 파일은 `frontend/src/components/organisms/`에 있다.
- CMS 카테고리는 단수·복수 모두 처리한다. `headline(s) → TITLE`, `article(s) → BODY`, `caption(s) → CAPTION`, `seo → SEO`다. `article(s)_translator`는 BODY로 저장되며 화면은 `category=articles&translator=1`로 URL을 정규화한다.
- CMS URL의 `userId`는 요청의 `x-user-id` 헤더로 전달된다. 서버는 해당 사용자를 조회하거나 생성한다. 기사 API에 JWT가 공통 적용된다고 가정하면 CMS 연동이 깨질 수 있다.
- 영속 교정은 먼저 `POST /articles/save`로 동일한 기사 키와 카테고리를 저장한다. 해당 조합이 없으면 기본 교정 SSE는 400을 반환한다. `local-`로 시작하는 키는 저장 요구를 우회한다.
- 기본 교정 스트림은 POST SSE이며 브라우저는 `fetch`와 `ReadableStream`을 사용한다. 요청 본문과 헤더, 스트림 응답 형식, 프록시 버퍼링, 중간 오류 처리까지 함께 확인한다.
- CMS의 결과 적용은 iframe의 `window.parent` 또는 팝업의 `window.opener`로 `postMessage`를 전송한다. 계약은 `{ type, payload: [{ original, styled }, ...] }`이며 문단 단위로 구성한다. 타입은 `STYLED_HEADLINES_RESULT`, `STYLED_ARTICLES_RESULT`, `STYLED_CAPTIONS_RESULT`, `STYLED_ARTICLES_TRANSLATOR_RESULT`, `STYLED_SEO_RESULT`다. 타입 문자열, 문단 매핑, 호출 대상을 변경할 때 CMS 수신 코드와 함께 검증한다. 현재 송신 대상 origin은 `*`다.

## 운영 구성과 변경 검증

- `docker-compose.prod.yml`은 프런트엔드와 백엔드를 브리지 네트워크로 연결하고 프런트엔드 포트만 기본 80으로 노출한다. DB 서비스는 개발용 Compose에 있으며, 운영 구성은 외부 PostgreSQL/RDS를 기대한다. 백엔드는 컨테이너 내부 8080에서 구동하며 Compose 헬스체크는 백엔드 `/health`를 조회한다.
- 배포 프런트엔드는 상대 경로로 API를 호출한다. 프런트엔드 Dockerfile이 사용하는 설정은 `frontend/nginx.docker.conf`다. 기사·가이드 외에 인증·사용자 경로와 문서 경로도 프록시하고, SSE를 위해 API 프록시 버퍼링을 끈다. 새 API 접두사를 도입하면 프록시 매칭과 브라우저 호출을 함께 검증한다.
- 백엔드 설정은 `backend/` 기준 `../.env`를 읽으며 Compose는 루트 `.env`를 컨테이너에 주입한다. 백엔드 시작 스크립트는 `uv sync`와 `alembic upgrade head`를 실행하고, `style_guides`가 비어 있을 때만 `style_guides.json`을 시드한다. 프로세스 시간대와 애플리케이션 날짜 직렬화 기준은 `Asia/Seoul`이다.
- 배포 전 개발 환경에서 기존 CMS URL, 저장→교정 스트림, 번역, SEO, 이력 조회·복원, 결과 적용 메시지를 변경 범위에 맞게 확인한다. 스키마 변경이 있으면 PostgreSQL에서 기존 데이터를 포함한 업그레이드와 복구 절차를 검증한다. 운영 반영 시에는 실제 배포 이미지 식별자, 설정, DB 리비전, 백업·복구 경로를 배포 담당자와 확인한다.
- 이전 읽기 전용 조사에서 확인 가능한 환경은 RAM 1.9 GiB, 스왑 0이었고 Docker 소켓 접근은 제한됐다. Claude Code, 빌드, 테스트와 마이그레이션 검증은 개인 PC에서 진행한다.

## 운영 체크아웃에만 남은 작업

비교 당시 수정된 추적 파일은 11개, 미추적 파일은 5개였다. 스타일가이드 생성 시 세 JSON 필드를 배열 그대로 저장하는 수정, ORM 인덱스 선언 정리, `2026-11-12_normalize_styleguide_json_arrays.py` 마이그레이션, `test_styleguide_json.py` 및 테스트 설정이 한 작업 묶음이다. 스타일가이드가 범위에 포함되면 최신 `main`에서 이 묶음을 검토하고 PostgreSQL로 확인한다.

별도 변경은 제목 생성과 SEO 요청에 쓰이는 모델 기본값 또는 폴백을 `o4-mini`에서 `gpt-5.6-terra`로 바꾸는 작업이다. API 제공자의 실제 지원 여부가 확인되지 않았으므로 개발 브랜치에 반영할 때 별도로 확인한다. 기타 변경으로 EC2 설치 가이드, `.gitignore`, 기사 서비스 공백, `AGENTS.md`, `frontend/front_logs.txt`, `opencode.json`이 있다. 필요한 소스와 작업 지침을 검토한 뒤 선별해서 옮긴다.

개발 에이전트는 PR에 변경 경로, 기존 CMS 호출에 대한 호환성, 테스트 결과, 마이그레이션·설정·프록시 변경 필요 여부를 기록한다.
