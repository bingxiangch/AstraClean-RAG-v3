import React, { useEffect, useState } from "react";
import { Routes, Route } from "react-router-dom";
import { ThemeProvider } from "@mui/material/styles";
import { CssBaseline, Box } from "@mui/material";

import { MainPage } from "./routes";
import { lightTheme, darkTheme } from "./themes";

const App = () => {
  const appname = "AstraClean-RAG";
  const [darkMode, setDarkMode] = useState(false);

  useEffect(() => {
    setDarkMode(localStorage.getItem("darkMode") === "true");
  }, []);

  const toggleDarkMode = () => {
    const next = !darkMode;
    localStorage.setItem("darkMode", next);
    setDarkMode(next);
  };

  return (
    <ThemeProvider theme={darkMode ? darkTheme : lightTheme}>
      <CssBaseline />
      <Box>
        <Routes>
          <Route
            path="/"
            element={
              <MainPage
                appname={appname}
                darkMode={darkMode}
                toggleDarkMode={toggleDarkMode}
              />
            }
          />
        </Routes>
      </Box>
    </ThemeProvider>
  );
};

export default App;
