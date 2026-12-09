"""Attach the Floo remote MCP server to an Upsonic agent.

Floo (https://getfloo.com/docs/guides/mcp) builds and runs production web
apps with your agent: hosting, Postgres, auth, scheduled jobs and storage,
managed through MCP. Its MCP server is hosted at
https://api.getfloo.com/mcp (Streamable HTTP), so there is nothing to run
locally. Authenticate with your Floo API key in the FLOO_KEY environment
variable.

Requires the MCP extra: pip install "upsonic[mcp]"
"""

import os

from upsonic import Agent, Task
from upsonic.tools.mcp import MCPHandler, StreamableHTTPClientParams

# Connect to the Floo remote MCP server with a Bearer API key.
floo = MCPHandler(
    server_params=StreamableHTTPClientParams(
        url="https://api.getfloo.com/mcp",
        headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
    ),
    tool_name_prefix="floo",
)

# The handler's tools (list_orgs, list_apps, create_app, plan_deploy,
# list_deploys, get_logs, set_env_var, and more) are registered on the
# agent with the floo_ prefix.
agent = Agent(model="openai/gpt-4o", tools=[floo])

task = Task(
    description=(
        "List my Floo organizations and apps. If I have no app yet, "
        "create one called 'hello-floo' and plan a deploy for it."
    )
)

result = agent.do(task)
print(result)
