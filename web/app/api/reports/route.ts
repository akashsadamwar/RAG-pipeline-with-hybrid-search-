import { forward } from "@/lib/api";

export const POST = (request: Request) =>
  forward(request, "/api/reports", "The report was not saved.");
