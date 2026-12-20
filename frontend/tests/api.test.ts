import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, errorMessage, setToken } from "@/lib/api";

afterEach(() => {
  vi.unstubAllGlobals();
  setToken(null);
});

describe("api", () => {
  it("sends the persona token and posts JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ok: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    setToken("tok");
    await api("/api/registry/promote", { body: { version: "3" } });
    const [url, init] = fetchMock.mock.calls[0] ?? [];
    expect(url).toBe("http://localhost:8105/api/registry/promote");
    expect(init.method).toBe("POST");
    expect(init.headers).toMatchObject({ Authorization: "Bearer tok", "Content-Type": "application/json" });
    expect(JSON.parse(init.body)).toEqual({ version: "3" });
  });

  it("raises the server's own explanation, including for validation errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(new Response(JSON.stringify({ detail: "v3 failed the promotion gate" }), { status: 409 })),
    );
    await expect(api("/api/registry/promote", { body: {} })).rejects.toMatchObject({
      status: 409,
      message: "v3 failed the promotion gate",
    });
    expect(errorMessage({ detail: [{ msg: "too small", loc: ["body", "planned_cycle"] }] }, "x")).toBe(
      "planned_cycle: too small",
    );
    expect(new ApiError(500, "m", null)).toBeInstanceOf(Error);
  });
});
