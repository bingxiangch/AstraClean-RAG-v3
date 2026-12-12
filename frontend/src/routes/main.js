import React, { useState } from "react";
import { Box } from "@mui/material";

import Header from "../components/Header";
import CleanPage from "../pages/CleanPage";
import ReviewPage from "../pages/ReviewPage";
import KnowledgePage from "../pages/KnowledgePage";

export const MainPage = (props) => {
  const [view, setView] = useState("clean");

  return (
    <Box id="outer" display="flex" flexDirection="column" height="100vh" width="100vw">
      <Box id="header" height="7%">
        <Header
          view={view}
          onChangeView={setView}
          text={props.appname}
          switch={props.darkMode}
          onToggleSwitch={props.toggleDarkMode}
        />
      </Box>
      <Box id="body" height="93%">
        {view === "clean" && <CleanPage onNavigate={setView} />}
        {view === "review" && <ReviewPage />}
        {view === "knowledge" && <KnowledgePage />}
      </Box>
    </Box>
  );
};
