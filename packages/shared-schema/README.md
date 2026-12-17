# Shared Schema (`packages/shared-schema`)

Canonical TypeScript interfaces for **CourtVision Studio**.

- `types.ts`: Shared by the Next.js Web Studio (`web/src/lib/types.ts`) and kept in strict 1:1 parity with `backend/app/schemas/models.py`.
- Mobile clients (Flutter / React Native / Swift) can generate Dart/Swift models from these contracts or from the live FastAPI OpenAPI spec at `/openapi.json`.
