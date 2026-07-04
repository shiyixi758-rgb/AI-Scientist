/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  env: {
    NEXT_PUBLIC_BACKEND_URL: process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000',
    NEXT_PUBLIC_LANGGRAPH_API_URL: process.env.NEXT_PUBLIC_LANGGRAPH_API_URL || '',
  },
  webpack(config) {
    // zod v4 provides a "zod/v3" subpath that some deps (zod-to-json-schema) rely on.
    // Ensure it resolves correctly in the server bundle.
    config.resolve.alias['zod/v3'] = require.resolve('zod/v3')
    return config
  },
}

module.exports = nextConfig
