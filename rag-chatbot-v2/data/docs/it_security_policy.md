---
title: Information Security Policy
access: [all]
---

# Information Security Policy

Owner: Security Operations. Last updated: 30 December 2026.

## Passwords and multi-factor authentication

Passwords must be at least 14 characters long. Passwords are not rotated on a schedule; they must be changed immediately if a compromise is suspected. Store all passwords in the company password manager, VaultKey.

Multi-factor authentication (MFA) is required for every company system. Employees use an authenticator app. Administrators and Finance staff must use a hardware security key (FIDO2). SMS codes are not an accepted second factor.

## Devices

All laptops must use full-disk encryption (BitLocker on Windows, FileVault on macOS) and lock automatically after 5 minutes of inactivity. Operating system updates must be installed within 7 days of release; critical security patches must be installed within 48 hours.

A lost or stolen device must be reported to Security Operations within 1 hour, by email to security@kestrel.example or by phone on +1-555-0142 extension 9. The device will be wiped remotely.

Personal phones may be used for email and chat only after enrolling in the MobileGuard device management programme. Personal devices must never be used to access Confidential data.

## Software

Install software only from the Software Center catalog. Any other software needs an approval ticket in ServiceHub, which Security Operations answers within 3 business days.

## Data classification

Company data is classified as Public, Internal, Confidential or Restricted. Customer data and source code are Confidential. Payment card data and encryption keys are Restricted. Restricted data may never be stored on laptops or in personal cloud storage.

## Network access

Use the company VPN whenever you are on public Wi-Fi. Production systems can only be reached through the always-on VPN.

## Remote work

Employees working remotely must use a company laptop and a password-protected home Wi-Fi network using WPA2 or WPA3. Screens must not be visible to other people when handling Confidential data.

## Removable media

USB storage devices are blocked by default. An exception needs a ServiceHub ticket and is valid for 30 days. Approved drives must be encrypted.

## AI tools

Only AI tools listed in the Software Center may be used for company work. Confidential and Restricted data must never be entered into public AI services.

## Backups

Production databases are backed up every 24 hours and backups are kept for 35 days. Restores are tested once per quarter.

## Phishing

Report suspicious email with the Report Phish button in your mail client; do not forward it. Security Operations responds within 4 business hours.

## Incident response

Security incidents are rated SEV1 to SEV3. For a SEV1 incident (confirmed exposure of customer data), Security Operations acknowledges within 15 minutes, the CISO is notified immediately, and affected customers are notified within 72 hours. A SEV2 incident is acknowledged within 1 hour and a SEV3 incident by the next business day.

## Visitors

Visitors must sign in at reception, wear a visitor badge and be escorted at all times.

## Security training

All employees complete Security Awareness training within 30 days of joining and then every 12 months.
