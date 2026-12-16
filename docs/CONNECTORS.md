# Connected tools

Open **Settings → Connections → Connected tools**. Built-in capability cards show the existing document, design, research, browser and code tools. Their normal permissions still apply.

Optional remote MCP connections start disabled. Opening the dialog, selecting a connection, importing a definition, and viewing diagnostics do not contact a server.

## Add a connection

1. Choose **New**, name it and enter its public HTTPS endpoint. Add the domain to Allowed Sites unless you use the all-public-domains option.
2. If needed, create an origin-bound credential in **Session Credentials**, then select its reference. Basic authentication uses the username/password. Bearer authentication uses the password field as the token; its username is ignored. Credential values are never stored in connector definitions or supplied to the model.
3. Click **Fetch tools** to explicitly contact the endpoint and preview its definitions. No tool runs. Read the schema for each tool you intend to allow.
4. Check those tools, enable the connection and **Save**. This is an operator permission, not an agent-editable setting. Tool execution also requires Agent Web Access and Autonomous Web Interaction.

The agent discovers saved connections with `connector_list`, retrieves one approved schema using `connector_list(connector_id=...)`, and calls `connector_call(connector_id=..., tool=..., arguments={...})`. No connection configuration is injected into every prompt.

## Permissions and results

- The endpoint must be public HTTPS on port443, without URL credentials or query tokens. DNS is checked and the actual connection uses the approved public IP. Redirects, cookies and local-network endpoints are refused.
- Existing domain permissions, request pacing and source cooldowns apply. Disabling web access or changing a connector's grants invalidates subsequent requests.
- Descriptions, annotations and results from a server are untrusted. An advertised read-only tool still needs interaction permission. Pandora's domain policy controls its connection to the service, not that service's own downstream network access.
- Input/output schemas are checked. Approved tool definitions are fingerprinted and compared with the server when establishing a session; changed definitions require review. Session handles remain in memory for up to five minutes. A schema fingerprint cannot prove that an external service behaves honestly.
- No arbitrary host process, local MCP shell command, file upload or credential grant is created. Tool arguments are the task data intentionally sent by the agent. Returned links are not automatically visited.
- A timeout or cancellation after submission may leave the remote outcome unknown. Calls are never automatically replayed; inspect the external result before deciding whether to retry.

## Sharing and support

**Export definition** removes credential references and disables both the connection and its tool grants. Importing a definition or restoring an agent archive also requires fresh permission review. Credentials must be connected separately on the receiving machine.

The optional adapter supports the MCP **2025-06-18 tools subset** over public Streamable HTTP, including JSON and response event streams. It does not support stdio/local servers, OAuth negotiation, server-supplied prompts, resource subscriptions, sampling, elicitation, or schemas requiring `$ref` resolution. Unsupported features fail explicitly. Windows and macOS use the same host transport and their existing credential vaults.

Compatibility was checked with mocked transports, not with external MCP services. No external server was installed, downloaded or tested during implementation. See the official [transport](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports), [lifecycle](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle) and [tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) specifications for the protocol.
