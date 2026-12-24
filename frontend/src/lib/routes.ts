/** Where the app lives (#151, #164). The landing page is `/`; the signed-in home is DASHBOARD_PATH; a new session
 * starts at START_PATH. Every link that means "start again" or "choose another column to predict" goes to START_PATH,
 * not to the landing page. */
export const START_PATH = "/start";
export const DASHBOARD_PATH = "/app";

/** Pages with the public header and footer rather than the app's sidebar (#164). */
export const PUBLIC_PATHS = ["/", "/login", "/register", "/forgot-password", "/reset-password", "/verify-email"];
