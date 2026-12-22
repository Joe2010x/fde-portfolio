# Acme Cloud — Messaging Runbook

## Queue topology
Email and SMS notifications go through RabbitMQ. Exchange `notify` is a topic
exchange; queues are `email.send` and `sms.send`. Message payloads must be JSON
with `tenant_id`, `template`, and `recipient`.

## Retry and dead letters
Each queue has a dead-letter exchange `notify.dlx`. Messages that fail 3 times
are routed to `notify.dead` and must be inspected within 24 hours. Replay a dead
message with the admin CLI: `acme-msg replay --queue notify.dead --id <msg-id>`.

## Docker deployment
The worker runs as two identical Docker services (`notify-worker-1`,
`notify-worker-2`) behind no load balancer; they compete on the queue.
Environment variables: `RABBIT_URL`, `SMTP_URL`, `SMS_API_KEY`. Health check is
`GET /healthz` on port 8081. Rolling restart: stop one worker, wait for the queue
to drain, then restart the other.

## Monitoring
Alert when `notify.dead` depth is greater than 10 for 5 minutes, or when queue
consumer count drops to zero. Dashboards are in Grafana folder "Messaging".
