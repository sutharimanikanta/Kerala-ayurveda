# Security

Do not commit API keys, `.env` files, credentials, private documents, uploaded
PDFs, local databases, caches, or personally identifying information.

Copy `.env.example` to `.env` and configure secrets through the local
environment or the hosting provider's secret manager. The checked-in example
contains placeholders only.

If a secret is accidentally committed:

1. Revoke or rotate it at the provider immediately.
2. Remove it from working-tree files and tracked artifacts.
3. Review and, when appropriate, rewrite Git history before publication.
4. Run a secret scan before pushing.

Public demo data and replay traces must be synthetic or explicitly cleared for
publication. Security reports should be sent privately to the repository
maintainer rather than filed as public issues.
