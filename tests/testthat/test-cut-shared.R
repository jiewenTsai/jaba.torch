# R/cut_units.R 的第二部分和 jaba.rtmb 的同名檔案是同一份文字：md5 不同就是只改了一邊
test_that("the second part of R/cut_units.R is the text that jaba.rtmb has", {
  file <- test_path("..", "..", "R", "cut_units.R")
  skip_if_not(file.exists(file), "the source files are not here")
  text <- readLines(file, encoding = "UTF-8")
  at <- which(text == "# ---- 和 jaba.rtmb 相同的函數 ----")
  expect_length(at, 1L)
  copy <- tempfile()
  on.exit(unlink(copy))
  writeBin(charToRaw(paste0(enc2utf8(text[-seq_len(at)]), "\n", collapse = "")), copy)
  expect_identical(unname(tools::md5sum(copy)), "428ce08748fb42c6b431140403f76bed",
    info = "Change the same functions in R/cut_units.R of jaba.rtmb, compare the two packages, then write the new md5 here")
})
