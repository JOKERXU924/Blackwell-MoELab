int main(int argc, char **argv) {
  try {
    require(argc == 8,
            "dynamic MODEL_DIR PRECISION PAGES BLOCK TOKENS SLOTS CHUNK");
#ifdef CONSISTENT
    struct Release {
      ~Release(){exact_release();}
    } release;
#endif
    Runtime r(argv[1], argv[2], stoi(argv[3]), stoi(argv[4]), stoi(argv[5]),
              stoi(argv[6]), stoi(argv[7]));
    cout << r.status() << endl;
    string line;
    while (getline(cin, line)) {
      bool launched = false;
      try {
        J j = J::parse(line);
        string op = j.at("op");
        if (op == "submit")
          cout << r.submit(j) << endl;
        else if (op == "restore")
          cout << r.restore(j) << endl;
        else if (op == "cancel")
          cout << r.cancel(j) << endl;
        else if (op == "state")
          cout << r.status() << endl;
        else if (op == "tick") {
          bool trace = j.value("trace", false);
          launched = true;
          cout << r.tick(trace) << endl;
        } else
          throw runtime_error("unknown operation");
      } catch (exception &e) {
        cout << J{{"error", e.what()}} << endl;
        if (launched)
          return 2;
      }
    }
  } catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
  }
}
