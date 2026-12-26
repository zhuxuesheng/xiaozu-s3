idf_component_register(
    SRCS "main.c"
         "xz_dot_s8_s3.S"
         "../../c/rules.c"
         "../../c/encode.c"
         "../../c/infer_i8.c"
    INCLUDE_DIRS "." "../../c"
)
