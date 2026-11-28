#include <templatematch/templatematch.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    tm_model* model = nullptr;
    tm_results* results = nullptr;
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
                std::cout << "tm_match --template IMAGE|--model FILE --input IMAGE [--mask IMAGE --output PNG --model-out FILE]\n"
                             "--pyramid -1 --contrast-low 25 --contrast-high 100 --otsu 0 --edge-method 0|1|2\n"
                             "--angle-start -180 --angle-end 180 --angle-step 1.0\n"
                             "--min-score 0.7 --max-matches 200 --max-overlap 0.5 --greediness 0.9\n"
                             "--scale-min 1.0 --scale-max 1.0 --scale-step 1.0 --min-visible-ratio 1.0\n"
                             "--min-contrast 0 --metric 0|1|2 --subpixel 0|1 --simd 0|1\n";
                return 0;
            }
            if (i + 1 >= argc || std::string(argv[i]).find("--") != 0) {
                throw std::runtime_error("Expected --option value; use --help");
            }
            args[argv[i] + 2] = argv[i + 1];
        }
        auto take = [&](const char* key, std::string fallback = std::string()) {
            auto it = args.find(key);
            if (it == args.end()) return fallback;
            auto v = it->second;
            args.erase(it);
            return v;
        };

        auto tpl = take("template"), model_in = take("model"), input = take("input"),
             mask_path = take("mask"), output = take("output"), model_out = take("model-out");
        if ((tpl.empty() && model_in.empty()) || input.empty()) {
            throw std::runtime_error("(--template or --model) and --input are required; use --help");
        }

        tm_create_options c;
        tm_find_options f;
        tm_create_options_default(&c);
        tm_find_options_default(&f);

        c.pyramid_levels = std::stoi(take("pyramid", "-1"));
        c.contrast_low = std::stof(take("contrast-low", "25"));
        c.contrast_high = std::stof(take("contrast-high", "100"));
        c.create_otsu = std::stoi(take("otsu", "0"));
        c.edge_method = std::stoi(take("edge-method", "0"));
        c.angle_start = std::stof(take("angle-start", "-180"));
        c.angle_end = std::stof(take("angle-end", "180"));
        c.angle_step = std::stof(take("angle-step", "1.0"));

        f.angle_start = c.angle_start;
        f.angle_end = c.angle_end;
        f.min_score = std::stof(take("min-score", "0.7"));
        f.max_matches = std::stoi(take("max-matches", "200"));
        f.max_overlap = std::stof(take("max-overlap", "0.5"));
        f.greediness = std::stof(take("greediness", "0.9"));
        f.scale_min = std::stof(take("scale-min", "1.0"));
        f.scale_max = std::stof(take("scale-max", "1.0"));
        f.scale_step = std::stof(take("scale-step", "1.0"));
        f.min_visible_ratio = std::stof(take("min-visible-ratio", "1.0"));
        f.min_contrast = std::stoi(take("min-contrast", "0"));
        f.metric = std::stoi(take("metric", "0"));
        f.subpixel_mode = std::stoi(take("subpixel", "0"));
        f.use_simd = std::stoi(take("simd", std::to_string(tm_simd_available())));

        if (!args.empty()) {
            throw std::runtime_error("Unknown option: --" + args.begin()->first);
        }

        auto check = [](int code) {
            if (code != TM_OK) throw std::runtime_error(tm_last_error());
        };

        cv::Mat s = cv::imread(input, cv::IMREAD_GRAYSCALE);
        if (s.empty()) throw std::runtime_error("Cannot decode input scene image: " + input);
        tm_image si{s.data, s.cols, s.rows, s.step};

        if (!model_in.empty()) {
            check(tm_model_read(model_in.c_str(), &model));
        } else {
            cv::Mat t = cv::imread(tpl, cv::IMREAD_GRAYSCALE), m;
            if (t.empty()) throw std::runtime_error("Cannot decode template image: " + tpl);
            tm_image ti{t.data, t.cols, t.rows, t.step}, mi{};
            if (!mask_path.empty()) {
                m = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);
                if (m.empty()) throw std::runtime_error("Cannot decode mask image: " + mask_path);
                mi = {m.data, m.cols, m.rows, m.step};
            }
            check(tm_model_create(&ti, m.empty() ? nullptr : &mi, &c, &model));
        }
        if (!model_out.empty()) check(tm_model_write(model, model_out.c_str()));

        check(tm_find(model, &si, &f, &results));

        cv::Mat annotated;
        if (!output.empty()) cv::cvtColor(s, annotated, cv::COLOR_GRAY2BGR);

        std::cout << std::setprecision(9);
        std::cout << "index,template_id,x,y,angle_deg,scale_x,scale_y,score,visible_ratio,matched_ratio\n";
        for (size_t i = 0; i < tm_results_count(results); ++i) {
            tm_match match{};
            check(tm_results_get(results, i, &match));
            std::cout << (i + 1) << ',' << match.template_id << ','
                      << match.x << ',' << match.y << ',' << match.angle_deg << ','
                      << match.scale_x << ',' << match.scale_y << ',' << match.score << ','
                      << match.visible_ratio << ',' << match.matched_ratio << '\n';

            if (!annotated.empty()) {
                size_t nb = 0;
                if (tm_results_bounding_box(results, i, nullptr, 0, &nb) == TM_OK && nb >= 4) {
                    std::vector<tm_point> bbox(nb);
                    tm_results_bounding_box(results, i, bbox.data(), nb, &nb);
                    std::vector<cv::Point> blue_poly;
                    for (const auto& pt : bbox) blue_poly.push_back({cvRound(pt.x), cvRound(pt.y)});
                    cv::polylines(annotated, blue_poly, true, cv::Scalar(255, 0, 0), 1, cv::LINE_AA);
                }
                size_t nc = 0;
                check(tm_results_contour(results, i, nullptr, 0, &nc));
                if (nc >= 4) {
                    std::vector<tm_point> box(nc);
                    check(tm_results_contour(results, i, box.data(), nc, &nc));
                    std::vector<cv::Point> poly;
                    for (const auto& pt : box) poly.push_back({cvRound(pt.x), cvRound(pt.y)});
                    cv::polylines(annotated, poly, true, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
                    cv::Point from((poly[0].x + poly[3].x) / 2, (poly[0].y + poly[3].y) / 2);
                    cv::Point to((poly[1].x + poly[2].x) / 2, (poly[1].y + poly[2].y) / 2);
                    double len = cv::norm(to - from);
                    if (len > 1e-3) {
                        cv::arrowedLine(annotated, from, to, cv::Scalar(0, 0, 255), 1, cv::LINE_AA, 0,
                                        std::min(0.25, 12.0 / len));
                    }
                }
                size_t n = 0;
                check(tm_results_details(results, i, nullptr, 0, &n));
                std::vector<tm_detail> points(n);
                if (n > 0) check(tm_results_details(results, i, points.data(), points.size(), &n));
                for (const auto& p : points) {
                    cv::Point2f center(p.x, p.y), tang(-p.dy * 0.4f, p.dx * 0.4f);
                    cv::Scalar col = p.score >= 0.8f
                        ? cv::Scalar(0, 255, 0)
                        : (p.score >= 0.4f ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 0, 255));
                    cv::line(annotated, center - tang, center + tang, col, 1, cv::LINE_AA);
                }
                cv::putText(annotated, std::to_string(i + 1),
                            cv::Point(cvRound(match.x) - 10, cvRound(match.y) + 10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
            }
        }
        if (!output.empty() && !cv::imwrite(output, annotated)) {
            throw std::runtime_error("Cannot save output image: " + output);
        }
        tm_results_free(results);
        tm_model_free(model);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        tm_results_free(results);
        tm_model_free(model);
        return 1;
    }
}
