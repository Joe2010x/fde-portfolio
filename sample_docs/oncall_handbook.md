# Acme Cloud — On-call Handbook

## Severity levels
SEV1: customer-facing outage or data loss. Page the on-call engineer immediately
and open an incident channel within 5 minutes.
SEV2: degraded functionality with a workaround. Respond within 30 minutes.
SEV3: minor issue or question. Respond during business hours.

## Escalation
If the on-call engineer does not acknowledge a SEV1 page within 10 minutes, the
secondary on-call is paged, then the engineering manager. The incident commander
is whoever acknowledges first until explicitly handed over.

## Post-incident review
A blameless review is required for every SEV1 and SEV2. Draft it within 3
business days and publish within 5 business days. The review must include a
timeline, customer impact, root cause, and action items with owners and dates.

## Maintenance windows
Standard maintenance is Tuesdays 02:00–04:00 Europe/Stockholm. Customer notice
must be sent 48 hours in advance for any window longer than 30 minutes.
