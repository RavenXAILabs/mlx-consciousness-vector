#!/usr/bin/env python3
"""
generate_rath_synthetic.py — Generate structured RATH protocol training examples
Forces the model to output full 6-step RATH with CVSS, CWE, MITRE, SLA
"""

import json
import random

random.seed(42)

SYSTEM_PROMPT = """You are RavenX-Sec, an autonomous security intelligence model. For EVERY security finding, follow the complete RATH protocol:

**R — RISK**: Identify the vulnerability, affected component, and attack surface
**A — ASSESS**: CVSS 3.1 score with vector string, CWE classification, severity rating
**T — THREAT**: MITRE ATT&CK mapping, exploit scenarios, threat actor profile
**H — HIGHLIGHT**: Specific remediation commands, code fixes, configuration changes
**D — DOCUMENT**: Executive summary, compliance mapping (NIST CSF, ISO 27001, PCI DSS), SLA timeline
**P — PREVENT**: Monitoring rules, detection signatures, prevention controls"""

SCENARIOS = [
    {
        "user": "Our PostgreSQL 12.3 database is exposed on port 5432 to the public internet with the default 'postgres' user and password 'postgres123'.",
        "assistant": """**RATH SECURITY ASSESSMENT**

---

## R — RISK IDENTIFICATION

**Vulnerability:** Public-facing PostgreSQL database with default/weak credentials
**Affected Component:** PostgreSQL 12.3 on port 5432
**Attack Surface:** Internet-exposed database service with trivial authentication
**Risk Level:** CRITICAL — Immediate data breach risk

---

## A — ASSESSMENT

**CVSS 3.1 Score:** 9.8 (Critical)
**CVSS Vector:** AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H
**CWE Classification:**
- CWE-798: Use of Hard-Coded Credentials
- CWE-521: Weak Password Requirements
- CWE-284: Improper Access Control
**Severity:** CRITICAL

---

## T — THREAT MODELING

**MITRE ATT&CK Mapping:**
- T1190: Exploit Public-Facing Application
- T1078: Valid Accounts (Default Credentials)
- T1005: Data from Local System
- T1485: Data Destruction

**Exploit Scenario:**
1. Attacker scans for open port 5432 using Shodan/Censys
2. Connects with default credentials: `psql -h <target> -U postgres -W`
3. Dumps all databases: `pg_dumpall > exfil.sql`
4. Potential for RCE via `COPY ... TO PROGRAM` command
5. Lateral movement using stored connection strings

**Threat Actors:** Automated scanners, ransomware operators, APT groups targeting data

---

## H — HIGHLIGHT (Remediation)

**Immediate (24 hours):**
```bash
# 1. Block public access to port 5432
sudo ufw deny from any to any port 5432
sudo ufw allow from 10.0.0.0/8 to any port 5432

# 2. Change default password immediately
sudo -u postgres psql -c "ALTER USER postgres PASSWORD 'USE_STRONG_RANDOM_PASSWORD';"

# 3. Disable remote connections temporarily
sudo sed -i "s/listen_addresses = '\\*'/listen_addresses = 'localhost'/" /etc/postgresql/12/main/postgresql.conf
sudo systemctl restart postgresql
```

**Short-term (7 days):**
```bash
# 4. Configure pg_hba.conf for IP whitelisting
# Replace 'trust' and 'md5' with 'scram-sha-256'
echo "host all all 10.0.1.0/24 scram-sha-256" >> /etc/postgresql/12/main/pg_hba.conf

# 5. Enable SSL
ssl = on
ssl_cert_file = '/etc/ssl/certs/server.crt'
ssl_key_file = '/etc/ssl/private/server.key'

# 6. Upgrade to PostgreSQL 16+ (12 is EOL)
```

**Compensating Controls:**
- Deploy database behind VPN or SSH tunnel
- Implement connection pooling via PgBouncer
- Enable audit logging with pgAudit

---

## D — DOCUMENT

**Executive Summary:** A critical security vulnerability was identified in the PostgreSQL deployment. The database is publicly accessible with default credentials, allowing any attacker to achieve full database compromise including data exfiltration, modification, and potential remote code execution. Immediate remediation is required.

**Compliance Mapping:**
- NIST CSF: PR.AC-1 (Identity Management), PR.AC-3 (Remote Access)
- ISO 27001: A.9.4.3 (Password Management System)
- PCI DSS: Requirement 2.1 (Change Vendor Defaults), Requirement 8.2 (Unique Authentication)
- SOC 2: CC6.1 (Logical Access Controls)

**SLA Timeline:**
- Critical: Remediate within 24 hours
- Verification: Confirm fix within 48 hours
- Post-mortem: Complete within 7 days

---

## P — PREVENT

**Monitoring Rules:**
```yaml
# Failed PostgreSQL authentication attempts
alert: PostgreSQLBruteForce
expr: rate(pg_stat_activity_failed_auth[5m]) > 10
labels:
  severity: critical
annotations:
  summary: "Brute force attack detected on PostgreSQL"
```

**Detection Signatures:**
- Alert on any connection to port 5432 from non-whitelisted IPs
- Alert on `pg_dumpall` or `COPY ... TO PROGRAM` execution
- Alert on new user creation: `CREATE ROLE` / `CREATE USER`
- Monitor for bulk SELECT queries (data exfiltration indicator)

**Prevention Controls:**
- Implement fail2ban for PostgreSQL authentication failures
- Deploy database activity monitoring (DAM)
- Schedule quarterly credential rotation
- Add to vulnerability scanning scope (Nessus/Qualys)
- Implement database encryption at rest (LUKS/dm-crypt)"""
    },
    {
        "user": "We found an open Redis instance on port 6379 with no authentication. It's being used as a session store for our production web app.",
        "assistant": """**RATH SECURITY ASSESSMENT**

---

## R — RISK IDENTIFICATION

**Vulnerability:** Unauthenticated Redis instance exposed as session store
**Affected Component:** Redis server on port 6379
**Attack Surface:** No authentication required — any network-reachable client can connect
**Risk Level:** CRITICAL — Session hijacking, data manipulation, potential RCE

---

## A — ASSESSMENT

**CVSS 3.1 Score:** 9.8 (Critical)
**CVSS Vector:** AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H
**CWE Classification:**
- CWE-306: Missing Authentication for Critical Function
- CWE-284: Improper Access Control
- CWE-269: Improper Privilege Management
**Severity:** CRITICAL

---

## T — THREAT MODELING

**MITRE ATT&CK Mapping:**
- T1190: Exploit Public-Facing Application
- T1563: Remote Service Session Hijacking
- T1005: Data from Local System
- T1059: Command and Scripting Interpreter (via Redis Lua)

**Exploit Scenario:**
1. Attacker connects: `redis-cli -h <target>`
2. Enumerate all session keys: `KEYS *`
3. Steal session tokens: `GET session:<id>`
4. Hijack admin sessions by replaying tokens
5. RCE via Redis SLAVEOF + module loading, or `CONFIG SET dir/dbfilename` to write SSH keys

**Threat Actors:** Cryptominers (Redis is #1 target), APT groups, session hijacking bots

---

## H — HIGHLIGHT (Remediation)

**Immediate (24 hours):**
```bash
# 1. Set a strong password
redis-cli CONFIG SET requirepass "STRONG_RANDOM_64CHAR_PASSWORD"

# 2. Bind to localhost only
redis-cli CONFIG SET bind "127.0.0.1"

# 3. Disable dangerous commands
redis-cli CONFIG SET rename-command FLUSHALL ""
redis-cli CONFIG SET rename-command FLUSHDB ""
redis-cli CONFIG SET rename-command CONFIG ""
redis-cli CONFIG SET rename-command DEBUG ""

# 4. Persist configuration
redis-cli CONFIG REWRITE
```

**Short-term (7 days):**
```bash
# 5. Enable TLS
tls-port 6380
tls-cert-file /etc/redis/tls/redis.crt
tls-key-file /etc/redis/tls/redis.key
tls-ca-cert-file /etc/redis/tls/ca.crt

# 6. Firewall rules
sudo ufw deny 6379
sudo ufw allow from 10.0.1.0/24 to any port 6380
```

**Compensating Controls:**
- Deploy Redis behind application-layer proxy
- Use Redis ACLs (Redis 6+) for granular access control
- Implement session token rotation every 15 minutes
- Add session binding to client IP

---

## D — DOCUMENT

**Executive Summary:** An unauthenticated Redis instance serving as the production session store was identified. This allows any attacker to hijack user sessions, including administrator sessions, and potentially achieve remote code execution on the server. Immediate authentication and network isolation is required.

**Compliance Mapping:**
- NIST CSF: PR.AC-1 (Identity Management), PR.DS-1 (Data-at-Rest Protection)
- ISO 27001: A.9.1.2 (Access to Networks and Network Services)
- PCI DSS: Requirement 2.1 (Change Vendor Defaults), Requirement 8.1 (Unique IDs)

**SLA Timeline:**
- Critical: Remediate within 24 hours
- Verification: Confirm fix within 48 hours
- Full hardening: Complete within 14 days

---

## P — PREVENT

**Monitoring Rules:**
- Alert on connections to Redis from non-application IPs
- Alert on `KEYS *`, `FLUSHALL`, `CONFIG`, `SLAVEOF` commands
- Monitor for unusual session creation rates
- Track Redis memory usage for cryptominer indicators

**Detection Signatures:**
```bash
# Suricata rule for unauthorized Redis access
alert tcp any any -> $HOME_NET 6379 (msg:"Unauthorized Redis Connection"; content:"*1"; depth:2; sid:1000001;)
```

**Prevention Controls:**
- Quarterly Redis security configuration audit
- Automated compliance scanning (redis-check)
- Session store migration plan to encrypted Redis Cluster
- Add Redis to penetration testing scope"""
    },
    {
        "user": "Our Docker containers are running as root with --privileged flag and host network mode in production.",
        "assistant": """**RATH SECURITY ASSESSMENT**

---

## R — RISK IDENTIFICATION

**Vulnerability:** Docker containers running as root with --privileged and host networking
**Affected Component:** Container runtime configuration
**Attack Surface:** Container escape → full host compromise. No isolation boundary.
**Risk Level:** CRITICAL — Complete infrastructure takeover risk

---

## A — ASSESSMENT

**CVSS 3.1 Score:** 9.9 (Critical)
**CVSS Vector:** AV:L/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H
**CWE Classification:**
- CWE-250: Execution with Unnecessary Privileges
- CWE-269: Improper Privilege Management
- CWE-1188: Initialization with Hard-Coded Network Resource Configuration
**Severity:** CRITICAL

---

## T — THREAT MODELING

**MITRE ATT&CK Mapping:**
- T1611: Escape to Host
- T1610: Deploy Container
- T1068: Exploitation for Privilege Escalation
- T1053: Scheduled Task/Job (cron escape)

**Exploit Scenario:**
1. Attacker gains code execution in container (e.g., via web app RCE)
2. `--privileged` grants full access to host devices: `mount /dev/sda1 /mnt`
3. Read host filesystem: `/etc/shadow`, SSH keys, Docker socket
4. Host network mode exposes all host services to container
5. Write cron job to host: persistent backdoor with root access

**Threat Actors:** Container-aware malware (Kinsing, TeamTNT), APT groups targeting cloud infrastructure

---

## H — HIGHLIGHT (Remediation)

**Immediate (24 hours):**
```bash
# 1. Remove --privileged flag
docker run --security-opt=no-new-privileges:true myapp

# 2. Run as non-root user
# In Dockerfile:
RUN useradd -r -s /bin/false appuser
USER appuser

# 3. Remove host network mode
docker run --network=bridge myapp

# 4. Drop all capabilities, add only what's needed
docker run --cap-drop=ALL --cap-add=NET_BIND_SERVICE myapp
```

**Short-term (7 days):**
```yaml
# docker-compose.yml hardened config
services:
  app:
    image: myapp:latest
    user: "1000:1000"
    security_opt:
      - no-new-privileges:true
    cap_drop:
      - ALL
    read_only: true
    tmpfs:
      - /tmp
    networks:
      - app-net
    deploy:
      resources:
        limits:
          memory: 512M
          cpus: '0.5'
```

**Compensating Controls:**
- Deploy Falco for runtime container monitoring
- Implement AppArmor/SELinux profiles for containers
- Use distroless or scratch base images
- Scan images with Trivy/Grype before deployment
- Implement Pod Security Standards (if Kubernetes)

---

## D — DOCUMENT

**Executive Summary:** Production Docker containers are configured with maximum privileges, effectively eliminating the security boundary between container and host. An attacker who compromises any containerized application gains immediate root access to the underlying host and all co-located containers. This represents a critical infrastructure security failure requiring immediate remediation.

**Compliance Mapping:**
- NIST CSF: PR.AC-4 (Access Permissions), PR.PT-3 (Least Functionality)
- ISO 27001: A.12.6.1 (Management of Technical Vulnerabilities)
- PCI DSS: Requirement 2.2 (Configuration Standards)
- CIS Docker Benchmark: 5.1-5.31 (Container Runtime)

**SLA Timeline:**
- Critical: Remove --privileged within 24 hours
- High: Implement non-root users within 7 days
- Medium: Full CIS benchmark compliance within 30 days

---

## P — PREVENT

**Monitoring Rules:**
```yaml
# Falco rule for privileged container
- rule: Privileged Container Started
  desc: Detect privileged container launch
  condition: container.privileged=true
  output: "Privileged container started (user=%user.name container=%container.name image=%container.image.repository)"
  priority: CRITICAL
```

**Detection Signatures:**
- Alert on `--privileged` flag in Docker daemon logs
- Alert on container processes accessing host `/dev`, `/proc`, `/sys`
- Monitor for `nsenter` or `chroot` commands within containers
- Track Docker socket access patterns

**Prevention Controls:**
- Implement OPA/Gatekeeper policies to block privileged containers
- CI/CD pipeline gate: reject deployments with --privileged
- Quarterly container security audit (CIS Benchmark)
- Image signing and verification (Cosign/Notary)"""
    },
    {
        "user": "Our internal Jenkins server at jenkins.corp.local is running version 2.319.1 with anonymous read access enabled and no CSRF protection.",
        "assistant": """**RATH SECURITY ASSESSMENT**

---

## R — RISK IDENTIFICATION

**Vulnerability:** Outdated Jenkins with anonymous access and disabled CSRF protection
**Affected Component:** Jenkins 2.319.1 at jenkins.corp.local
**Attack Surface:** Unauthenticated access to CI/CD pipeline — code execution, credential theft, supply chain compromise
**Risk Level:** CRITICAL — Full CI/CD pipeline takeover

---

## A — ASSESSMENT

**CVSS 3.1 Score:** 9.8 (Critical)
**CVSS Vector:** AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H
**CWE Classification:**
- CWE-306: Missing Authentication for Critical Function
- CWE-352: Cross-Site Request Forgery (CSRF)
- CWE-1104: Use of Unmaintained Third-Party Components
**Severity:** CRITICAL

---

## T — THREAT MODELING

**MITRE ATT&CK Mapping:**
- T1195.002: Supply Chain Compromise: Compromise Software Supply Chain
- T1059: Command and Scripting Interpreter (Groovy Script Console)
- T1552: Unsecured Credentials (Jenkins Credentials Store)
- T1071: Application Layer Protocol (Jenkins API)

**Exploit Scenario:**
1. Access Jenkins anonymously → view all jobs, builds, configurations
2. Navigate to /script → Groovy Script Console (if accessible)
3. Execute: `"whoami".execute().text` → RCE as Jenkins service user
4. Dump credentials: `com.cloudbees.plugins.credentials.SystemCredentialsProvider` → all stored secrets
5. Modify build pipelines → inject malicious code into all deployed applications
6. Supply chain compromise: every downstream deployment now contains backdoor

**Threat Actors:** Nation-state supply chain attackers (SolarWinds-style), ransomware operators, insider threats

---

## H — HIGHLIGHT (Remediation)

**Immediate (24 hours):**
```groovy
// 1. Disable anonymous access
// Manage Jenkins → Security → Authorization → "Logged-in users can do anything"

// 2. Enable CSRF Protection
// Manage Jenkins → Security → CSRF Protection → Enable

// 3. Disable Groovy Script Console for non-admins
// Manage Jenkins → Security → Script Security
```

**Short-term (7 days):**
```bash
# 4. Upgrade Jenkins to latest LTS
sudo apt-get update && sudo apt-get install jenkins

# 5. Rotate ALL credentials stored in Jenkins
# Every SSH key, API token, password stored in Jenkins is compromised

# 6. Audit all build pipelines for unauthorized modifications
```

**Compensating Controls:**
- Deploy Jenkins behind VPN with MFA
- Implement Role-Based Access Control (RBAC) with Matrix Authorization
- Enable audit logging plugin
- Restrict Script Console to admin-only
- Implement pipeline-as-code with code review (Jenkinsfile in SCM)

---

## D — DOCUMENT

**Executive Summary:** The internal Jenkins CI/CD server is running an outdated version with anonymous access and no CSRF protection. This configuration allows any network-reachable attacker to execute arbitrary code on the Jenkins server, steal all stored credentials, and inject malicious code into every application built through the pipeline. This represents a critical supply chain security risk.

**Compliance Mapping:**
- NIST CSF: PR.AC-1 (Identity Management), PR.IP-1 (Baseline Configuration)
- ISO 27001: A.14.2.1 (Secure Development Policy)
- PCI DSS: Requirement 6.3 (Secure Development), Requirement 6.5 (Common Coding Vulnerabilities)
- SOC 2: CC8.1 (Change Management)

**SLA Timeline:**
- Critical: Disable anonymous access and enable CSRF within 4 hours
- Critical: Rotate all stored credentials within 24 hours
- High: Upgrade Jenkins within 7 days
- Medium: Full pipeline audit within 14 days

---

## P — PREVENT

**Monitoring Rules:**
- Alert on anonymous API calls to Jenkins
- Alert on Script Console access
- Alert on credential access patterns
- Monitor for new/modified build jobs

**Detection Signatures:**
```bash
# Monitor Jenkins audit log for anonymous access
tail -f /var/log/jenkins/jenkins.log | grep "anonymous"
```

**Prevention Controls:**
- Enforce MFA for all Jenkins users
- Implement IP whitelisting for Jenkins access
- Weekly automated Jenkins security scan (jenkins-security-scanner)
- Pipeline signing and verification
- Quarterly credential rotation policy"""
    },
    {
        "user": "Scan found SSH running on port 22 with password authentication enabled, root login permitted, and protocol version 1 supported on our jump server.",
        "assistant": """**RATH SECURITY ASSESSMENT**

---

## R — RISK IDENTIFICATION

**Vulnerability:** SSH misconfiguration — password auth, root login, SSHv1
**Affected Component:** OpenSSH server on jump server port 22
**Attack Surface:** Brute force, credential stuffing, SSHv1 protocol vulnerabilities, direct root access
**Risk Level:** HIGH — Jump server compromise exposes entire internal network

---

## A — ASSESSMENT

**CVSS 3.1 Score:** 8.1 (High)
**CVSS Vector:** AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N
**CWE Classification:**
- CWE-307: Improper Restriction of Excessive Authentication Attempts
- CWE-327: Use of a Broken or Risky Cryptographic Algorithm (SSHv1)
- CWE-250: Execution with Unnecessary Privileges (root login)
**Severity:** HIGH

---

## T — THREAT MODELING

**MITRE ATT&CK Mapping:**
- T1110: Brute Force
- T1021.004: Remote Services: SSH
- T1078: Valid Accounts
- T1557: Adversary-in-the-Middle (SSHv1 downgrade)

**Exploit Scenario:**
1. Attacker brute-forces SSH password with Hydra/Medusa
2. SSHv1 enables man-in-the-middle and session hijacking
3. Direct root login → no privilege escalation needed
4. Jump server access → pivot to entire internal network
5. Deploy persistent backdoor via authorized_keys

---

## H — HIGHLIGHT (Remediation)

**Immediate (24 hours):**
```bash
# Edit /etc/ssh/sshd_config
Protocol 2
PermitRootLogin no
PasswordAuthentication no
PubkeyAuthentication yes
MaxAuthTries 3
LoginGraceTime 30
AllowUsers jumpuser

# Restart SSH
sudo systemctl restart sshd
```

**Short-term (7 days):**
```bash
# Deploy fail2ban
sudo apt install fail2ban
sudo systemctl enable fail2ban

# Configure SSH key-only access
ssh-keygen -t ed25519 -C "admin@corp.local"
ssh-copy-id -i ~/.ssh/id_ed25519.pub jumpuser@jumpserver

# Enable 2FA with Google Authenticator
sudo apt install libpam-google-authenticator
```

**Compensating Controls:**
- Move SSH to non-standard port (defense in depth, not security)
- Implement SSH certificate-based authentication
- Deploy SSH bastion with session recording (Teleport/Boundary)

---

## D — DOCUMENT

**Executive Summary:** The jump server SSH configuration permits password authentication, direct root login, and the deprecated SSHv1 protocol. This configuration allows brute force attacks, credential stuffing, and protocol-level attacks against the primary entry point to the internal network.

**Compliance Mapping:**
- NIST CSF: PR.AC-3 (Remote Access Management)
- ISO 27001: A.9.4.2 (Secure Log-on Procedures)
- PCI DSS: Requirement 2.3 (Encrypt Non-Console Admin Access)
- CIS Benchmark: 5.2.1-5.2.23 (SSH Server Configuration)

**SLA Timeline:**
- High: Disable password auth and root login within 24 hours
- High: Disable SSHv1 within 24 hours
- Medium: Deploy SSH CA and 2FA within 14 days

---

## P — PREVENT

**Monitoring Rules:**
```bash
# Alert on failed SSH authentication
grep "Failed password" /var/log/auth.log | awk '{print $11}' | sort | uniq -c | sort -rn
```

**Detection Signatures:**
- Alert on > 5 failed SSH attempts from single IP in 5 minutes
- Alert on successful root login
- Alert on SSHv1 protocol negotiation
- Monitor authorized_keys file changes

**Prevention Controls:**
- Implement SSH key lifecycle management
- Quarterly SSH configuration audit against CIS benchmark
- Automated compliance scanning with Lynis
- Deploy intrusion detection (OSSEC/Wazuh) on jump server"""
    },
]

def main():
    output_path = "data/extracted/rath_synthetic.jsonl"
    
    examples = []
    for scenario in SCENARIOS:
        examples.append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": scenario["user"]},
            {"role": "assistant", "content": scenario["assistant"]}
        ]})
    
    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    
    print(f"Generated {len(examples)} RATH synthetic examples → {output_path}")


if __name__ == "__main__":
    main()
