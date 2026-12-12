import React from "react";
import {
  AppBar,
  FormControlLabel,
  Stack,
  Toolbar,
  Typography,
} from "@mui/material";
import ThemeSwitch from "./ThemeSwitch";

const NAV = [
  ["clean", "Clean"],
  ["review", "Review"],
  ["knowledge", "Knowledge"],
];

const Header = (props) => (
  <AppBar position="sticky" sx={{ height: "100%" }}>
    <Toolbar variant="dense" sx={{ height: "100%" }}>
      <Typography variant="h3" fontWeight="bold" flex={1}>
        {props.text}
      </Typography>
      <Stack direction="row" spacing={4} alignItems="center" flex={1}>
        {NAV.map(([view, label]) => (
          <Typography
            key={view}
            variant="h5"
            onClick={() => props.onChangeView(view)}
            sx={{
              cursor: "pointer",
              textDecoration: props.view === view ? "underline" : "none",
            }}
          >
            {label}
          </Typography>
        ))}
      </Stack>
      <Stack direction="row" spacing={1} alignItems="center">
        <Typography>Light</Typography>
        <FormControlLabel
          control={
            <ThemeSwitch
              checked={props.switch}
              onChange={(event) => props.onToggleSwitch(event.target.checked)}
            />
          }
        />
        <Typography>Dark</Typography>
      </Stack>
    </Toolbar>
  </AppBar>
);

export default Header;
