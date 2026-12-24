import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

const upload = vi.fn();
vi.mock("@/api/client", async (original) => ({
  ...(await original<typeof import("@/api/client")>()),
  uploadCsv: (file: File) => upload(file),
}));

const { UploadPage } = await import("./UploadPage");

function choose(name: string) {
  const input = document.querySelector('input[type="file"]') as HTMLInputElement;
  const file = new File(["x"], name, { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" });
  fireEvent.change(input, { target: { files: [file] } });
}

describe("UploadPage with an Excel workbook (#163)", () => {
  it("accepts .xlsx and says which sheet was read and what did not come through", async () => {
    upload.mockResolvedValue({
      session_id: "s", session_token: "t", file_name: "book.xlsx", row_count: 12, column_count: 3, columns: ["a", "b", "c"],
      converted_from: { format: "xlsx", sheet: "Data", sheets: ["Data", "Notes"], formulas_without_values: 2 },
    });
    render(<MemoryRouter><UploadPage /></MemoryRouter>);
    const input = document.querySelector('input[type="file"]') as HTMLInputElement;
    expect(input.accept).toContain(".xlsx");
    choose("book.xlsx");
    expect(await screen.findByText(/Read from the sheet “Data”/)).toBeTruthy();
    expect(screen.getByText(/the first of 2/)).toBeTruthy();
    expect(screen.getByText(/2 formula cells have no saved value/)).toBeTruthy();
  });
});

describe("UploadPage samples", () => {
  it("uploads a bundled sample as if it were chosen from disk", async () => {
    upload.mockResolvedValue({ session_id: "s", session_token: "t", file_name: "subscription_churn.csv", row_count: 1218, column_count: 13, columns: [] });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("a,b\n1,2\n", { status: 200 })));
    render(<MemoryRouter><UploadPage /></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Use the subscription churn sample" }));
    expect(await screen.findByText(/1,218 rows, 13 columns/)).toBeTruthy();
    expect(upload.mock.calls[upload.mock.calls.length - 1][0].name).toBe("subscription_churn.csv");
    vi.unstubAllGlobals();
  });
});
