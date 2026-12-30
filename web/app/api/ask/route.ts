import { forward } from "@/lib/api";

export const POST = (request: Request) => forward(request, "/api/ask", "Search failed.");
