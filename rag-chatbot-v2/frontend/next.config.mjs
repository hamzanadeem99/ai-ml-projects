/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone", // a small self-contained server for the Docker image
  reactStrictMode: true,
  poweredByHeader: false,
  compress: false, // compression would buffer the event stream; the reverse proxy compresses everything else
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
        ],
      },
    ];
  },
};

export default nextConfig;
