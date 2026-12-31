"use client";

import { type FormEvent, useState } from "react";

export function AccessGate({ onSubmit, message }: { onSubmit: (key: string) => void; message?: string }) {
  const [value, setValue] = useState("");
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (value.trim()) onSubmit(value.trim());
  };
  return (
    <form className="gate" onSubmit={submit}>
      <label htmlFor="access-key">Access key</label>
      <input id="access-key" type="password" autoComplete="off" spellCheck={false} value={value} onChange={(e) => setValue(e.target.value)} required />
      <button type="submit" className="primary">
        Continue
      </button>
      {message ? <p role="alert" className="error">{message}</p> : null}
    </form>
  );
}
