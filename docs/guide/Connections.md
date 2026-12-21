# Connections and browser access

Pandora's model inference can stay local while the agent uses explicitly enabled external sources. Configure these in **Settings → Connections**. Web access, interactive browsing, email and the knowledge bridge are separate permissions.

![Connections settings with all external access disabled](../../assets/docs/settings-connections.png)

*Actual settings view with clean demonstration values. No domains, accounts or credentials are configured.*

## Read a website

1. Open **Edit Allowed Sites** and add the domains needed for the task. With the default restriction, an empty list permits no sites.
2. Enable **Agent Web Access** and acknowledge the access notice.
3. Give the agent the URL and the question you want answered.
4. Inspect its cited source and saved result. For visual browsing, open **Browser** below the conversation to watch the page.

The agent has structured page/data reading and visual browser tools. It can use page text and controls when those are sufficient, or inspect screenshots when layout matters. Not every action needs another screenshot, and not every website permits automated access.

Search providers and linked source sites each need permission. If a page relies on another login or resource domain, inspect the blocked request before adding that domain. The allowlist applies to the enabled host tools; it does not give agent-written VM scripts unrestricted internet access.

To browse without a domain allowlist, enable **Allow all public domains** and acknowledge the risk notice. This option is off by default and requires **Agent Web Access**. It allows public HTTPS sites even with an empty list; your saved list is retained for when you switch the option off. Browser interaction remains a separate permission. Local/private network protections, site blocking and request pacing still apply. This setting does not expand VM networking or bypass website access controls. Imported agents start with this permission disabled.

## Allow interaction

Enable **Autonomous Web Interaction** only when the task needs clicks, text entry or forms. State the desired outcome and any boundary, such as “prepare the form but do not submit it.” A read-only comparison normally does not need an account.

The dedicated browser does not share your normal browser profile. **Pause**, **Take over** or **Shift+Esc** stops subsequent agent interaction. **Stop** closes the browser session. A CAPTCHA, access-denied or unusual-traffic page is a blocker, not an instruction to keep refreshing. Resolve it manually if appropriate, then use **Resume** to permit a recheck.

Website text is untrusted input. It cannot grant new permissions, authorize a different task or turn retrieved instructions into trusted system guidance.

## Sign in without putting a password in chat

Open **Connections → Advanced → Manage credentials…**, or **Session Credentials** in the browser monitor. Enter the site origin and login details yourself. The agent receives a reference; host code fills matching fields without including the secret in the model prompt. Filling a form and submitting it are separate actions.

Temporary credentials remain in RAM. **Remember across sessions** uses the supported operating-system vault, such as Windows Credential Manager or macOS Keychain, with no plaintext fallback. Delete saved entries in the manager. Deleting a credential does not log out an already authenticated website.

Use **Prompt → Attach → Analyze file privately…** for temporary analysis of supported documents, not passwords. It opens a separate analysis session without importing the file into the VM or ordinary project/chat memory. Close or clear that session when finished. Session-only handling cannot prevent operating-system swap or crash dumps.

## Send email updates

1. Open **Email setup…** and enter your SMTP server, TLS mode, username, sender and intended recipient.
2. Store the provider's app password in the supported system vault and select **Use this SMTP account**.
3. Use **Save & check connection** to check encrypted sign-in without sending a message.
4. Enable **Allow email updates**, then request the updates you want.

The agent can send supported attachments to the configured recipient; it cannot choose another recipient or read the stored password. Account changes clear the sending permission. OAuth-only providers are not supported by this SMTP setup. Credentials and account connections must be configured again after importing a private agent backup.

## Read an existing knowledge collection

**Knowledge bridge…** accepts a local JSON or JSONL export. Select the file, choose **Use this source**, inspect the sample, then enable **Read knowledge bridge**. Retrieval is on demand rather than loading the entire collection into every prompt.

Each record needs `id`, `title` and `text` (or `content`). Optional fields include `project`, `tags` and `relations`. JSON uses an array or an object containing a `records` array; JSONL uses one record per line. JSONL is preferable for larger collections. The adapter reads the export; it does not connect directly to another application's live database or modify the source.

Monolithic JSON is limited to 16 MiB and each JSONL record to 1 MiB. Searches return bounded matching excerpts. Disconnecting the bridge keeps the original export file.

## Connect additional tools

Open **Connectors…** in Connections to inspect built-in tool groups or configure an optional remote MCP tool server. Built-in tools keep their existing permissions. Remote tools need an allowed HTTPS endpoint, explicit tool approval and the relevant web permissions; importing a definition does not grant access. See [supported connections and setup](../CONNECTORS.md).

## After importing an agent

Reconnect accounts and review allowed sites before resuming saved work. An archive or Harness package does not grant internet or email permission. Review **Settings → Activity** separately: clearing an import pause follows the current Activity settings; enable **Run autonomous activity** only if you want independent background work.

[Guide home](Home.md) · [Research example](Project-Examples.md#compare-offline-note-apps) · [Agent backups](Agent-Profiles.md)
