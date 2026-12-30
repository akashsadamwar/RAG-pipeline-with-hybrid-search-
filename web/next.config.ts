import type { NextConfig } from "next";

const config: NextConfig = {
  poweredByHeader: false,
  // Both would make `next dev` write an AGENTS.md.
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default config;
