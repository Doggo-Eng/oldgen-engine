/**
 * Models discover constants.
 *
 * Endpoints and settings for the Models Discover dialog.
 */

/**
 * llama.app model catalog. Empty by default: no catalog is fetched until an
 * operator opts in by setting this URL.
 */
export const MODELS_DISCOVER_CATALOG_URL = '';

/**
 * Catalog repos fetched in parallel per batch; small on purpose so the HF API
 * is not hit with the whole catalog at once.
 */
export const MODELS_DISCOVER_CATALOG_BATCH = 4;
