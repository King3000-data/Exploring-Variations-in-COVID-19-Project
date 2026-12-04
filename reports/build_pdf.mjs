// Render reports/covid-mortality-report.html to PDF with Playwright's Chromium.
// Usage: node reports/build_pdf.mjs   (needs `npm i playwright` or a global Playwright install)
import { chromium } from "playwright";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(pathToFileURL(path.join(here, "covid-mortality-report.html")).href, { waitUntil: "networkidle" });
await page.pdf({ path: path.join(here, "covid-mortality-report.pdf"), format: "A4", preferCSSPageSize: true, printBackground: true });
await browser.close();
console.log("wrote reports/covid-mortality-report.pdf");
