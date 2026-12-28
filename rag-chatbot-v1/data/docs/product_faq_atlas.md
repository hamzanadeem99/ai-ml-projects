---
title: Atlas Platform Customer FAQ
access: [all]
---

# Atlas Platform: Customer FAQ

Atlas is Kestrel Analytics' cloud analytics platform. This FAQ is written for customers and the support team.

## Plans and pricing

- Starter: $49 per user per month, up to 5 users, 10 dashboards, 30 days of data retention.
- Business: $99 per user per month, unlimited users, 100 dashboards, 13 months of data retention, SAML single sign-on (SSO).
- Enterprise: custom pricing, unlimited dashboards, data retention configurable up to 7 years, SAML SSO and SCIM user provisioning, dedicated support.

Every plan starts with a free 14-day trial; no credit card is required. Annual plans can be refunded in full within 30 days of purchase. Monthly plans are not refundable, but they can be cancelled at any time and stay active until the end of the billing period.

## API rate limits

Rate limits are 60 requests per minute on Starter, 600 requests per minute on Business and 3,000 requests per minute on Enterprise. Requests over the limit receive HTTP 429 with a Retry-After header.

## Uptime SLA and credits

Business plans have a 99.9% monthly uptime SLA and Enterprise plans have a 99.95% SLA. If monthly uptime falls below the SLA but stays at or above 99.0%, the customer receives a service credit of 10% of that month's fee. If uptime falls below 99.0%, the credit is 25%.

## Support

Starter customers get email support with a reply within 2 business days. Business customers get 24x5 chat support with a first response within 4 hours. Enterprise customers get 24x7 support with a 1-hour response time for P1 issues.

## Common error codes

- ATL-4031: connector credentials have expired. Re-authorize the data source in Settings > Connections.
- ATL-5002: the query timed out after 120 seconds. Narrow the date range or add a filter.
- ATL-4290: the API rate limit was exceeded. Wait for the Retry-After period before retrying.

## Data and security

Atlas is SOC 2 Type II certified. Data is encrypted with AES-256 at rest and TLS 1.2 or higher in transit. Enterprise customers can choose EU (Frankfurt) or US (Virginia) data residency. CSV exports are limited to 1 million rows; use the Export API for larger exports.

## Connectors

Atlas has six native connectors: PostgreSQL, MySQL, BigQuery, Snowflake, Salesforce and Google Analytics 4.
