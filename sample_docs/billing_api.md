# Acme Cloud — Billing API Guide

## Authentication
Every Billing API request must include a bearer token in the `Authorization` header.
Tokens are scoped to a single tenant. A token issued for tenant A returns HTTP 403
when used against tenant B resources. Rotate tokens every 90 days.

## Invoices
`GET /v1/invoices/{id}` returns an invoice with line items, VAT, and status
(`draft`, `open`, `paid`, `void`). Invoices are immutable once status is `paid`.
To correct a paid invoice, issue a credit note with `POST /v1/credit-notes`.

## Recurring payments
Subscriptions are billed on the billing anchor date set at creation. Failed charges
are retried on day 1, day 3, and day 7; after the third failure the subscription
moves to `past_due` and an email is sent to the tenant billing contact.
Idempotency: send an `Idempotency-Key` header on `POST /v1/payments`; keys are
kept for 24 hours.

## Webhooks
Webhook events are signed with HMAC-SHA256 in the `X-Acme-Signature` header.
Retries use exponential backoff for up to 6 attempts over 12 hours. A receiver
that returns 2xx within 5 seconds is considered successful.

## Rate limits
Default limit is 100 requests per minute per tenant. `429` responses include a
`Retry-After` header in seconds.
