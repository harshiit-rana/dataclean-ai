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
