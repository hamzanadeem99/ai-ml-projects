export const dynamic = "force-dynamic";

/** Liveness for the container health check. It does not call the backend, so the web tier restarts only if it is itself broken. */
export function GET() {
  return Response.json({ status: "ok" });
}
