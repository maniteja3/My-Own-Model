import Keycloak from "keycloak-js";

export const KEYCLOAK_CONFIG = {
  url: import.meta.env.VITE_KEYCLOAK_URL || "http://localhost:8081",
  realm: import.meta.env.VITE_KEYCLOAK_REALM || "helios",
  clientId: import.meta.env.VITE_KEYCLOAK_CLIENT_ID || "helios-frontend",
};

const keycloak = new Keycloak(KEYCLOAK_CONFIG);

export default keycloak;
