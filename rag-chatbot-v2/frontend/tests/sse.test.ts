import { parseSse } from "@/lib/sse";

function bodyOf(...chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      chunks.forEach((c) => controller.enqueue(encoder.encode(c)));
      controller.close();
    },
  });
}

async function collect(body: ReadableStream<Uint8Array>) {
  const out = [];
  for await (const message of parseSse(body)) out.push(message);
  return out;
}

describe("parseSse", () => {
  it("parses events split across arbitrary chunk boundaries", async () => {
    const messages = await collect(bodyOf("event: sta", "tus\ndata: {\"a\"", ":1}\n\nevent: done\nda", "ta: {}\n\n"));
    expect(messages).toEqual([
      { event: "status", data: '{"a":1}' },
      { event: "done", data: "{}" },
    ]);
  });

  it("handles CRLF line endings, even when a CR and its LF arrive in different chunks", async () => {
    const messages = await collect(bodyOf("event: status\r", "\ndata: x\r\n\r", "\n"));
    expect(messages).toEqual([{ event: "status", data: "x" }]);
  });

  it("ignores comments and keep-alives, and joins multi-line data", async () => {
    const messages = await collect(bodyOf(": ping\n\nevent: answer\ndata: line one\ndata: line two\n\n"));
    expect(messages).toEqual([{ event: "answer", data: "line one\nline two" }]);
  });

  it("delivers a final event that has no trailing blank line", async () => {
    expect(await collect(bodyOf("event: done\ndata: {}"))).toEqual([{ event: "done", data: "{}" }]);
  });

  it("decodes multi-byte characters split across chunks", async () => {
    const bytes = new TextEncoder().encode("data: caf\u00e9 \u203a ok\n\n");
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, 9));
        controller.enqueue(bytes.slice(9));
        controller.close();
      },
    });
    expect(await collect(stream)).toEqual([{ event: "message", data: "caf\u00e9 \u203a ok" }]);
  });
});
